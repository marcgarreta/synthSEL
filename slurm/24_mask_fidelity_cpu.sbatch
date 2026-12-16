#!/bin/bash
#SBATCH -J synthsel-fidelity
#SBATCH -p short

#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH -o logs/%x-%j.out
# Mask fidelity of the synthetic lesions: the real-trained segmenter on the synthetic scans
# (scripts/evaluation/evaluate_mask_fidelity.py).
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"

uv run --extra dl python -I scripts/evaluation/evaluate_mask_fidelity.py --xs "${XS:-$LUSTRE/crosssec}" \
  --nl "${NL:-$LUSTRE/newlesion}" --models "$RUNS/crosssec" --seed "${SEED:-0}" --limit "${LIMIT:-54}" \
  --out "${OUT:-$RESULTS/mask_fidelity}"
