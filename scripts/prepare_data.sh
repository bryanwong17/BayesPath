#!/bin/bash
# Usage: bash scripts/prepare_data.sh SLIDE_DIR CLAM_DIR
# SLIDE_DIR/<task>/ holds the slides of a task; CLAM_DIR is a clone of https://github.com/mahmoodlab/CLAM.
set -euo pipefail
SLIDE_DIR=$(realpath "$1")
CLAM_DIR=$(realpath "$2")
DATA_DIR=$(realpath -m "${DATA_DIR:-data}")

for TASK in tcga gtex panda tcga_expert_vqa tcga_slidebench; do
  (cd "$CLAM_DIR" && python create_patches_fp.py --source "$SLIDE_DIR/$TASK" --save_dir "$DATA_DIR/$TASK/clam" \
    --patch_size 4096 --step_size 4096 --seg --patch --preset tcga.csv)
  python preprocess.py --task "$TASK" --slide_dir "$SLIDE_DIR/$TASK" --coord_dir "$DATA_DIR/$TASK/clam/patches" \
    --data_dir "$DATA_DIR"
done
