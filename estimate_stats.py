import argparse
import glob
import json
import os

import numpy as np

from bayespath.belief import estimate_confusion, likelihood_ratio, normalize, verdict
from bayespath.data import CLASSIFICATION, fold_of


def estimate(results, iterations):
    scans = np.array([r["scan"] for r in results])
    verdicts = [verdict([view["p_yes"] for view in r["trail"]]) for r in results]
    encoder_bias = scans.mean(0)
    verifier_bias = np.mean([q.mean(0) for q in verdicts], 0)
    prior = np.array([normalize(np.log(likelihood_ratio(s, encoder_bias))) for s in scans])
    votes = [np.argmax(likelihood_ratio(q, verifier_bias), 1) for q in verdicts]
    fractions = np.array([np.bincount(v, minlength=scans.shape[1]) / len(v) for v in votes])
    return {"encoder_bias": encoder_bias, "verifier_bias": verifier_bias,
            "confusion": estimate_confusion(prior, fractions, iterations)}


def main():
    p = argparse.ArgumentParser(description="Estimate the label-free statistics from a first pass (run.py --first_pass).")
    p.add_argument("--task", required=True, choices=CLASSIFICATION)
    p.add_argument("--run", required=True, help="output directory of the first pass")
    p.add_argument("--stats_dir", required=True)
    p.add_argument("--iterations", type=int, default=50, help="EM iterations")
    args = p.parse_args()

    results = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.run, args.task, "*.json")))]
    folds = {}
    for fold in (0, 1):                                           # cross-fitting: estimated on the other fold
        stats = estimate([r for r in results if fold_of(r["slide"]) != fold], args.iterations)
        folds[fold] = {name: value.round(6).clip(1e-6).tolist() for name, value in stats.items()}
    os.makedirs(args.stats_dir, exist_ok=True)
    with open(os.path.join(args.stats_dir, f"{args.task}.json"), "w") as f:
        json.dump({"choices": results[0]["choices"], "folds": folds}, f)


if __name__ == "__main__":
    main()
