import re
import zlib

import numpy as np

OBSERVER_SYSTEM = (
    "A conversation between a curious user and an AI medical assistant specialized in pathology image analysis. "
    "The assistant can interpret pathology images, describe observed features, and provide possible explanations "
    "based on medical knowledge, "
    "but will never give a definitive diagnosis or prescribe treatment. "
    "The assistant must always maintain a polite, clear, and professional tone. "
    "All answers should be supported by established, reliable medical sources. "
    "The assistant should carefully consider visual details in pathology images, such as cell morphology, staining "
    "patterns, and tissue architecture. "
    "If choices are given, the answer must be given from the choices."
    "If Missing information is given, you need to focus on this part of the image."
)

VERIFIER_SYSTEM = (
    "Judge whether the pathology evidence in <Evidence Description> supports "
    "the hypothesis in <Category Description>. "
    "Respond with only 'yes' if the evidence supports the hypothesis, otherwise 'no'."
)
VERIFIER_TEMPLATE = (
    "<|im_start|>system\n" + VERIFIER_SYSTEM + "<|im_end|>\n<|im_start|>user\n"
    "{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
VERIFIER_MAX_CHARS = 12000

NEGATIONS = (
    "not observed", "not typically observed", "least evident", "least likely to be present", "absent",
    "not identified", "not present", "not seen", "not noted", "not involved", "not represented",
    "not typically associated", "which is not", "is not found",
)
ALL_OF_THE_ABOVE = {"all of the above", "all the above", "all above"}
NONE_OF_THE_ABOVE = {"none of the above", "none above"}


def observer_prompt(question, choices, coords=None, magnification=None):
    meta = ""
    if coords is not None:
        meta = f"[IMAGE META] Patch coordinates: ({coords[0]},{coords[1]}) | Magnification: {magnification}x\n\n"
    return (f"{meta}Question: {question}\n\n"
            "Answer the question and list the pathological features visible in the image that support your answer."
            f"\nChoices: {choices}")


def verifier_prompt(question, choice, choices, observation):
    negated = any(n in question.lower() for n in NEGATIONS)
    pair = (f"<Instruct>:{_instruction(negated)}\n"
            f"<Evidence Description>:{observation}\n"
            f"<Category Description>:{_hypothesis(question.strip(), choice, choices, negated)}")
    return VERIFIER_TEMPLATE.format(pair[:VERIFIER_MAX_CHARS])


def _instruction(negated):
    if negated:
        return ("Assume the pathology option (hypothesis) is true. "
                "This is a negation-style pathology question, so a correct hypothesis means the named feature "
                "is absent, not observed, or less evident than the alternatives in the slide. "
                "Evaluate how likely the observed evidence would be under this assumption. "
                "If the evidence matches this negation-style hypothesis, respond 'yes'. "
                "If the evidence instead suggests the feature is present or prominent, respond 'no'.")
    return ("Assume the pathology option (hypothesis) is true. "
            "Evaluate how likely the observed evidence would be under this assumption. "
            "If the evidence is expected given the hypothesis, respond 'yes'. "
            "If the evidence would be unlikely or contradictory, respond 'no'.")


def _hypothesis(question, choice, choices, negated):
    option = _expand(choice, choices)
    if negated:
        return (f"Pathology question: {question}\n"
                f"Hypothesis: The correct answer is '{choice}' because this feature is absent, "
                f"not observed, or less evident than the alternatives in the slide.\n"
                f"If this is true, the slide should indicate that '{option}' is missing, "
                f"not supported by the evidence, or less evident than the other options.")
    return (f"Pathology question: {question}\n"
            f"Hypothesis: The correct answer is '{choice}'.\n"
            f"If this is true, the slide should show: {option}")


def _clean(text):
    return " ".join(text.lower().split())


def _expand(choice, choices):
    name = _clean(choice)
    choices = [c.strip() for c in choices]
    others = [c for c in choices if _clean(c) not in {name} | ALL_OF_THE_ABOVE | NONE_OF_THE_ABOVE]
    letters = dict.fromkeys(ord(x) - ord("a") for x in re.findall(r"\b([a-z])\b", name))
    named = "; ".join(choices[i] for i in letters if i < len(choices))
    if name in ALL_OF_THE_ABOVE:
        return "This means all listed non-meta options are supported: " + "; ".join(others)
    if name in NONE_OF_THE_ABOVE:
        return "This means none of the listed non-meta options are supported: " + "; ".join(others)
    if named and re.fullmatch(r"both\s+[a-z]\s+and\s+[a-z]", name):
        return "This means both referenced options are supported: " + named
    if named and re.fullmatch(r"(either\s+)?[a-z]\s+or\s+[a-z]", name):
        return "This means one of the referenced options is supported: " + named
    if named and re.fullmatch(r"neither\s+[a-z]\s+nor\s+[a-z]", name):
        return "This means neither referenced option is supported: " + named
    return choice.strip()


def shuffle_choices(choices, key):
    names = [_clean(c) for c in choices]
    if any(re.search(r"\b[a-d]\b\s*(?:and|or|&|,)\s*\b[a-d]\b", n) for n in names):
        return list(choices)
    free = [i for i, n in enumerate(names) if n not in ALL_OF_THE_ABOVE | NONE_OF_THE_ABOVE]
    order = iter(np.random.default_rng(zlib.crc32(key.encode())).permutation(free))
    return [choices[next(order)] if i in free else c for i, c in enumerate(choices)]
