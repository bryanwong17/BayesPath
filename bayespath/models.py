import math
import os
from contextlib import contextmanager

import numpy as np
from vllm import LLM, SamplingParams

from bayespath.prompts import OBSERVER_SYSTEM, observer_prompt, verifier_prompt


@contextmanager
def use_gpu(index):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index] if visible else str(index)
    try:
        yield
    finally:
        if visible is None:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible


def load_llm(model, gpu, memory, **kwargs):
    with use_gpu(gpu):
        return LLM(model, dtype="bfloat16", max_model_len=8192, max_num_seqs=64, gpu_memory_utilization=memory,
                   generation_config="vllm", **kwargs)


class Observer:
    def __init__(self, model, gpu, memory, temperature, top_p, max_tokens, seed):
        self.llm = load_llm(model, gpu, memory, limit_mm_per_prompt={"image": 1})
        self.sampling = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)

    def describe(self, inputs):
        conversations = [
            [{"role": "system", "content": OBSERVER_SYSTEM},
             {"role": "user", "content": [{"type": "image_pil", "image_pil": image},
                                          {"type": "text", "text": observer_prompt(*prompt)}]}]
            for image, *prompt in inputs]
        outputs = self.llm.chat(conversations, self.sampling, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outputs]


class Verifier:
    def __init__(self, model, gpu, memory):
        self.llm = load_llm(model, gpu, memory)
        self.sampling = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)

    def score(self, questions, observations):
        prompts = [verifier_prompt(q.text, c, q.choices, o)
                   for q, o in zip(questions, observations) for c in q.choices]
        outputs = iter(self.llm.generate(prompts, self.sampling, use_tqdm=False))
        return [np.array([self.p_yes(next(outputs)) for _ in q.choices]) for q in questions]

    @staticmethod
    def p_yes(output):
        logprob = {"yes": -30.0, "no": -30.0}
        for token in output.outputs[0].logprobs[0].values():
            word = token.decoded_token.strip().lower()
            if word in logprob:
                logprob[word] = max(logprob[word], token.logprob)
        p = 1.0 / (1.0 + math.exp(logprob["no"] - logprob["yes"]))
        return min(max(p, 1e-6), 1 - 1e-6)
