#!/bin/bash
#SBATCH -J synthsel-sim
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# With a (partially) trained checkpoint: inpainting accuracy on held-out patients, then
# synthetic follow-ups (3 time points, renderers on the same masks) and their evaluation.
#   CKPT=$RUNS/inpaint3d/step_020000.pt sbatch slurm/04_simulate_evaluate.sbatch
# Options (environment variables):
#   LIMIT    test pairs simulated (default 30; 0 = all)
#   RENDER   renderers (default "heuristic diffusion": NiftySeg, needed by "published", is not
#            installed on FT3; run "published" locally on the same pairs and seed)
#   SKIP_INPAINT=1   skip evaluate_inpainting.py (~3 h), e.g. when it already ran for this CKPT
#   GROW_MM="lo hi"  growth rate range in mm per step (default: simulate_followup.py's)
#   TAG      name of the output folders (default: checkpoint file name)
#   SIM_ARGS extra arguments for simulate_followup.py, e.g. "--growth pv --grow-pct 2 20"
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail   # a failed stage stops the job instead of running the next one on nothing
CKPT="${CKPT:-$RUNS/inpaint3d/last.pt}"
LIMIT="${LIMIT:-30}"
RENDER="${RENDER:-heuristic diffusion}"
TAG="${TAG:-$(basename "$CKPT" .pt)}"
GROW=()
[[ -n "${GROW_MM:-}" ]] && read -r -a GROW <<< "--grow-mm $GROW_MM"
echo "checkpoint $CKPT | render $RENDER | limit $LIMIT | tag $TAG | ${GROW[*]:-default growth}"

if [[ "${SKIP_INPAINT:-0}" != 1 ]]; then
  uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py --cache "$CACHE" \
    --checkpoint "$CKPT" --n 300 --out "$RESULTS/inpainting_$TAG"
fi

# shellcheck disable=SC2086  # RENDER is a list of words
uv run --extra dl python -I scripts/synthesis/simulate_followup.py --cache "$CACHE" --pairs test \
  --limit "$LIMIT" --steps 3 --render $RENDER "${GROW[@]}" --checkpoint "$CKPT" \
  ${SIM_ARGS:-} --out "$SIM/$TAG"

uv run python -I scripts/evaluation/evaluate_followup.py --sim "$SIM/$TAG" --cache "$CACHE" \
  --out "$RESULTS/followup_$TAG"
