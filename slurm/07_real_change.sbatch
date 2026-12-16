#!/bin/bash
#SBATCH -J synthsel-realchg
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Paired realism: render the real change of each pair (ImaginEM test new lesions; Open MS
# longitudinal change mask) with the heuristic and diffusion renderers and compare with the real
# follow-up (scripts/evaluation/evaluate_real_change.py).
#   CKPT=$RUNS/inpaint3d/step_120000.pt sbatch slurm/07_real_change.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
CKPT="${CKPT:-$RUNS/inpaint3d/step_120000.pt}"
TAG="${TAG:-$(basename "$CKPT" .pt)}"
echo "checkpoint $CKPT"
uv run --extra dl python -I scripts/evaluation/evaluate_real_change.py openms --raw "$REPO/data/raw/openms_longitudinal" \
  --checkpoint "$CKPT" --out "$RESULTS/real_change_$TAG/openms"
uv run --extra dl python -I scripts/evaluation/evaluate_real_change.py imaginem --cache "$CACHE" \
  --checkpoint "$CKPT" --out "$RESULTS/real_change_$TAG/imaginem"
