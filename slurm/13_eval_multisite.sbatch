#!/bin/bash
#SBATCH -J synthsel-eval-ms
#SBATCH --qos=medium
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 16:00:00
#SBATCH -o logs/%x-%j.out
# Multi-site experiment, step 3 (GPU): evaluate one checkpoint on
#   imaginem   inpainting accuracy, ImaginEM test split (in domain; 300 regions per kind)
#   mslesseg   inpainting accuracy, MSLesSeg test patients (site seen only by the multisite arm)
#   openms     inpainting accuracy, Open MS cross-sectional (site seen by no model)
#   realchg    paired realism, Open MS longitudinal (where growth rims were too dark)
#   random     ImaginEM test, `random` regions across lesion borders (summary split by layout:
#              L empty = tissue against a lesion, partial, full)
#   thick      ImaginEM test, shells 2.5-5 mm deep on lesions of >= 600 voxels (growth thicker
#              than the 0.8-2.5 mm of the rim training regions)
#   CKPT=$RUNS/inpaint3d_ft_control/last.pt TAG=ft_control sbatch slurm/13_eval_multisite.sbatch
#   CKPT=$RUNS/inpaint3d/step_120000.pt TAG=final120k PARTS="mslesseg openms" sbatch ...
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
CKPT="${CKPT:?set CKPT}"
TAG="${TAG:?set TAG}"
PARTS="${PARTS:-imaginem mslesseg openms realchg}"
N_EXT="${N_EXT:-150}"   # regions per kind on the external sets (300 on ImaginEM)
echo "checkpoint $CKPT | tag $TAG | parts $PARTS"
for part in $PARTS; do
  case "$part" in
    imaginem) uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py --cache "$CACHE" \
        --checkpoint "$CKPT" --n 300 --out "$RESULTS/inpainting_${TAG}" ;;
    mslesseg) uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py \
        --cache "$LUSTRE/mslesseg_cache" --split test --checkpoint "$CKPT" --n "$N_EXT" \
        --out "$RESULTS/inpainting_${TAG}_mslesseg" ;;
    openms) uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py \
        --cache "$LUSTRE/openms_cross_cache" --split test --checkpoint "$CKPT" --n "$N_EXT" \
        --out "$RESULTS/inpainting_${TAG}_openms" ;;
    random) uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py --cache "$CACHE" \
        --checkpoint "$CKPT" --n 300 --kinds random --fill-n 0 \
        --out "$RESULTS/inpainting_${TAG}_random" ;;
    thick) uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py --cache "$CACHE" \
        --checkpoint "$CKPT" --n 300 --kinds rim --rim-depth 2.5 5 --min-lesion-voxels 600 \
        --fill-n 0 --out "$RESULTS/inpainting_${TAG}_thick" ;;
    realchg) uv run --extra dl python -I scripts/evaluation/evaluate_real_change.py openms \
        --raw "$REPO/data/raw/openms_longitudinal" --checkpoint "$CKPT" \
        --out "$RESULTS/real_change_${TAG}/openms" ;;
    *) echo "unknown part $part"; exit 1 ;;
  esac
done
