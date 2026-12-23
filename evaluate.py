import argparse
import glob
import json
import os

import numpy as np

from bayespath.data import CLASSIFICATION, TASKS, load_questions


def score(run_dir, task, num_questions):
    results = [json.load(open(f)) for f in glob.glob(os.path.join(run_dir, task, "*.json"))]
    assert len(results) == num_questions, f"{run_dir}/{task}: {len(results)} of {num_questions} questions are done"
    answer = np.array([r["answer"] for r in results])
    correct = answer == np.array([r["prediction"] for r in results])
    if task in CLASSIFICATION:                                    # balanced accuracy
        return 100 * np.mean([correct[answer == c].mean() for c in np.unique(answer)])
    return 100 * correct.mean()


def main():
    p = argparse.ArgumentParser(description="Score runs of BayesPath (mean and standard deviation over runs).")
    p.add_argument("runs", nargs="+", help="output directories of run.py")
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--questions", default="MultiPathQA.csv")
    args = p.parse_args()

    sizes = {t: len(load_questions(args.questions, t)) for t in args.tasks}
    scores = np.array([[score(run, t, sizes[t]) for run in args.runs] for t in args.tasks])
    rows = [(t, "BACC" if t in CLASSIFICATION else "ACC", s) for t, s in zip(args.tasks, scores)]
    rows.append(("average", "", scores.mean(0)))
    for name, metric, s in rows:
        std = f" ± {s.std(ddof=1):.1f}" if len(s) > 1 else ""
        print(f"{name:<16}{metric:<6}{s.mean():.1f}{std}   ({', '.join(f'{x:.1f}' for x in s)})")


if __name__ == "__main__":
    main()
