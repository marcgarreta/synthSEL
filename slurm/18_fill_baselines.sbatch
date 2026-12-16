#!/bin/bash
#SBATCH -J synthsel-fill
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Established fills as baselines for the inpainting accuracy (Results 2.2, Table "fill"):
# healthy regions filled by naive / heuristic / NiftySeg / diffusion, and real lesions removed
# by the same four. NiftySeg must be built first (slurm/00b_build_niftyseg.sh).
#   CKPT=$LUSTRE/synthsel_runs/inpaint3d/step_120000.pt TAG=final120k sbatch slurm/18_fill_baselines.sbatch
# Writes $RESULTS/inpainting_<TAG>_fill (read by scripts/tables/make_tables.py, table "fill").
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
CKPT="${CKPT:-$RUNS/inpaint3d/last.pt}"
TAG="${TAG:-$(basename "$CKPT" .pt)}"
N="${N:-100}"
[[ -x "${NIFTYSEG_BIN:-$HOME/opt/niftyseg/bin}/seg_FillLesions" ]] \
  || { echo "ERROR: seg_FillLesions not found: run slurm/00b_build_niftyseg.sh"; exit 1; }
echo "checkpoint $CKPT | tag $TAG | regions per kind $N"
uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py --cache "$CACHE" \
  --checkpoint "$CKPT" --kinds lesion healthy --n "$N" --fill-n "$N" \
  --out "$RESULTS/inpainting_${TAG}_fill"
