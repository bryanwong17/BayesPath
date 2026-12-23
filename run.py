import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from bayespath.agent import BayesPath
from bayespath.data import CLASSIFICATION, TASKS, Slide, fold_of, load_questions, load_stats
from bayespath.encoder import Encoder
from bayespath.models import Observer, Verifier


def parse_args():
    p = argparse.ArgumentParser(description="Run BayesPath on a MultiPathQA task.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--questions", default="MultiPathQA.csv")
    p.add_argument("--stats_dir", default="stats", help="label-free answer biases and confusion matrices")
    p.add_argument("--first_pass", action="store_true",
                   help="collect the verdicts from which estimate_stats.py estimates the statistics")
    p.add_argument("--output_dir", default="results/seed0")
    p.add_argument("--seed", type=int, default=0)
    # Models
    p.add_argument("--encoder", default="hf_hub:MahmoodLab/conch")
    p.add_argument("--observer", default="WenchuanZhang/Patho-R1-7B")
    p.add_argument("--verifier", default="Qwen/Qwen3-Reranker-4B")
    p.add_argument("--gpus", type=int, nargs=2, default=[0, 1], metavar=("OBSERVER", "VERIFIER"))
    p.add_argument("--temperature", type=float, default=0.7, help="Observer sampling")
    p.add_argument("--top_p", type=float, default=0.95, help="Observer sampling")
    p.add_argument("--max_tokens", type=int, default=1024, help="Observer sampling")
    # BayesPath
    p.add_argument("--rounds", type=int, default=25, help="T, views after the thumbnail")
    p.add_argument("--tau", type=float, default=0.95, help="belief at which the agent answers")
    p.add_argument("--mass", type=float, default=0.95, help="m, belief mass of the rivals")
    p.add_argument("--num_questions", type=int, default=None, help="run only the first questions")
    p.add_argument("--workers", type=int, default=16, help="threads that load the images")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = os.path.join(args.output_dir, args.task)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, f"{args.task}_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    def path(question):
        return os.path.join(output_dir, f"{question.id}.json")

    questions = load_questions(args.questions, args.task)[:args.num_questions]
    questions = [q for q in questions if not os.path.exists(path(q))]
    if not questions:
        return print(f"{args.task}: all questions are done")

    stats = {0: {}, 1: {}}
    if args.first_pass:
        args.tau = float("inf")                                   # read every view
    elif args.task in CLASSIFICATION:
        choices, stats = load_stats(args.stats_dir, args.task)
        assert all(q.choices == choices for q in questions), "the statistics belong to other candidates"

    encoder = Encoder(args.encoder, device="cpu")
    embeddings = {c: encoder.encode_candidates(list(c))
                  for c in tqdm({tuple(q.choices) for q in questions}, desc="Encode candidates")}
    agents = [BayesPath(q, Slide(args.data_dir, args.task, q.slide), embeddings[tuple(q.choices)], encoder.logit_scale,
                        stats[fold_of(q.slide)], args.rounds, args.tau, args.mass, args.seed)
              for q in tqdm(questions, desc="Scan slides")]

    def save(agent):
        with open(path(agent.question) + ".tmp", "w") as f:
            json.dump(agent.result(), f, indent=1, ensure_ascii=False)
        os.replace(path(agent.question) + ".tmp", path(agent.question))

    shared = args.gpus[0] == args.gpus[1]
    observer = Observer(args.observer, args.gpus[0], 0.55 if shared else 0.9, args.temperature, args.top_p,
                        args.max_tokens, args.seed)
    verifier = Verifier(args.verifier, args.gpus[1], 0.35 if shared else 0.9)

    # Each round reads one view for every unfinished question and sends them to the models as one batch.
    active = agents
    with ThreadPoolExecutor(args.workers) as pool, tqdm(total=len(agents), desc=args.task) as bar:
        while active:
            looks = [(a, a.look()) for a in active if not a.done]
            looks = [(a, look) for a, look in looks if look is not None]
            if looks:
                inputs = list(pool.map(lambda x: x[0].observe(x[1]), looks))
                observations = observer.describe(inputs)
                scores = verifier.score([a.question for a, _ in looks], observations)
                for (agent, look), observation, p_yes in zip(looks, observations, scores):
                    agent.weigh(look, observation, p_yes)
            for agent in active:
                if agent.done:
                    save(agent)
                    bar.update()
            active = [a for a in active if not a.done]


if __name__ == "__main__":
    main()
