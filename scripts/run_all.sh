#!/bin/bash
# Usage: bash scripts/run_all.sh [extra arguments of run.py]
set -euo pipefail

for SEED in 0 1 2; do
  for TASK in tcga gtex panda tcga_expert_vqa tcga_slidebench; do
    python run.py --task "$TASK" --seed "$SEED" --output_dir "results/seed$SEED" "$@"
  done
done
python evaluate.py results/seed0 results/seed1 results/seed2
