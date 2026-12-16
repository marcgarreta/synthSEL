#!/bin/bash
#SBATCH -J synthsel-filling-ds
#SBATCH -p short
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 05:00:00
#SBATCH -o logs/%x-%j.out
# CPU only: tissue segmentation (FSL FAST) and Jacobian between visits after lesion filling
# (scripts/evaluation/evaluate_filling_downstream.py), on the volumes saved by
# `scripts/evaluation/evaluate_filling.py --save-volumes` (slurm/19_filling.sbatch with EXTRA).
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
uv run --extra dl python -I scripts/evaluation/evaluate_filling_downstream.py \
  --volumes "${VOLUMES:-$LUSTRE/filling_vol/imaginem}" \
  --out "${OUT:-$RESULTS/filling_downstream/imaginem}" --workers 6
