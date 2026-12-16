#!/bin/bash
#SBATCH -J synthsel-resample
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Ablation: RePaint resampling (as in MSRepaint) on the inpainting-accuracy test.
# Same 300 regions per kind as results/inpainting_<ckpt> (fixed seeds), so the two runs can be
# compared region by region. About RESAMPLE times slower than the plain run (~3 h).
#   CKPT=$LUSTRE/synthsel_runs/inpaint3d/step_120000.pt RESAMPLE=2 TAG=final120k_resample2 \
#     sbatch slurm/09_resample_ablation.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
CKPT="${CKPT:-$RUNS/inpaint3d/last.pt}"
RESAMPLE="${RESAMPLE:-2}"
TAG="${TAG:-$(basename "$CKPT" .pt)_resample$RESAMPLE}"
echo "checkpoint $CKPT | resample $RESAMPLE | tag $TAG"

uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py --cache "$CACHE" \
  --checkpoint "$CKPT" --n 300 --resample "$RESAMPLE" --out "$RESULTS/inpainting_$TAG"
