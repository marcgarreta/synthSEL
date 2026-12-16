#!/bin/bash
#SBATCH -J v2-eval
#SBATCH -p gpu
#SBATCH --gres=gpu:h200:1
#SBATCH -c 12
#SBATCH --mem=120G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x-%j.out
# Evaluate a v2 checkpoint (or any checkpoint) on the lesion-filling sets and on inpainting
# accuracy. Only synthSEL is run: FSL, NiftySeg and LIT results come from CESGA
# (results/filling/<set>/<method>), since the inputs and cases are the same.
#   RUN=R3 sbatch slurm/drago/eval_v2.sbatch
#   RUN=R3 SETS="brainweb" sbatch -p interactive --gres=gpu:l40:1 slurm/drago/eval_v2.sbatch
# Sets: brainweb (public), lemon and imaginem (patient-derived: only once they are on Drago),
# inpainting (ImaginEM test patches, as evaluate_inpainting.py on CESGA).
source "${SLURM_SUBMIT_DIR:-.}/slurm/drago/env.sh"
require_gpu
set -eo pipefail
RUN="${RUN:?set RUN=R1, R2 or R3 (or CKPT=... TAG=...)}"
CKPT="${CKPT:-$RUNS/inpaint3d_v2_$RUN/last.pt}"
TAG="${TAG:-v2_$RUN}"
SETS="${SETS:-brainweb lemon imaginem inpainting}"
METHODS="synthsel synthsel_t1 synthsel_mean synthsel_t1_mean"
echo "checkpoint $CKPT | tag $TAG | sets $SETS"
for s in $SETS; do
  case "$s" in
    brainweb|lemon)
      uv run --extra dl python -I scripts/evaluation/evaluate_filling.py "$s" \
        --cases "$LUSTRE/filling/$s" --checkpoint "$CKPT" --methods $METHODS \
        --out "$RESULTS/filling_$TAG/$s" ;;
    imaginem)
      uv run --extra dl python -I scripts/evaluation/evaluate_filling.py imaginem --cache "$CACHE" \
        --limit 30 --checkpoint "$CKPT" --methods $METHODS --out "$RESULTS/filling_$TAG/imaginem" ;;
    inpainting)
      uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py --cache "$CACHE" \
        --checkpoint "$CKPT" --n 300 --out "$RESULTS/inpainting_$TAG" ;;
    *) echo "unknown set $s"; exit 1 ;;
  esac
done
