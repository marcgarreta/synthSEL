#!/bin/bash
#SBATCH -J synthsel-fidelity
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Mask fidelity of the synthetic lesions: the real-trained segmenter on the synthetic scans
# (scripts/evaluation/evaluate_mask_fidelity.py).
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
uv run --extra dl python -I scripts/evaluation/evaluate_mask_fidelity.py --xs "${XS:-$LUSTRE/crosssec}" \
  --nl "${NL:-$LUSTRE/newlesion}" --models "$RUNS/crosssec" --seed "${SEED:-0}" \
  --out "${OUT:-$RESULTS/mask_fidelity}"
