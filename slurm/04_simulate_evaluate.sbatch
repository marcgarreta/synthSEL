#!/bin/bash
#SBATCH -J synthsel-sim
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# With a (partially) trained checkpoint: inpainting accuracy on held-out patients, then
# synthetic follow-ups (3 time points, heuristic / published / diffusion renderers on the
# same masks) and their evaluation.
#   CKPT=$RUNS/inpaint3d/step_020000.pt sbatch slurm/04_simulate_evaluate.sbatch
# LIMIT (default 30) = test pairs simulated; 0 = all.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
CKPT="${CKPT:-$RUNS/inpaint3d/last.pt}"
LIMIT="${LIMIT:-30}"
TAG="${TAG:-$(basename "$CKPT" .pt)}"
echo "checkpoint $CKPT"

uv run --extra dl python -I scripts/evaluate_inpainting.py --cache "$CACHE" \
  --checkpoint "$CKPT" --n 300 --out "$RESULTS/inpainting_$TAG"

uv run --extra dl python -I scripts/simulate_followup.py --cache "$CACHE" --pairs test \
  --limit "$LIMIT" --steps 3 --render heuristic published diffusion --checkpoint "$CKPT" \
  --out "$SIM/$TAG"

uv run python -I scripts/evaluate_followup.py --sim "$SIM/$TAG" --cache "$CACHE" \
  --out "$RESULTS/followup_$TAG"
