#!/bin/bash
#SBATCH -J synthsel-finetune
#SBATCH --qos=medium
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x-%j.out
# Multi-site experiment, step 2 (GPU): continue the 120k-step model for EXTRA more steps, on
#   ARM=control   ImaginEM only (same data as before: isolates the effect of extra steps)
#   ARM=multisite ImaginEM + MSLesSeg train (combined cache from 11_prepare_multisite)
#   ARM=transplant ImaginEM only; part of the healthy regions (0.15 of 0.25) take the shape and
#                 relative position of real lesions of other training scans (diffusion.patches
#                 `transplant`), so lesion filling is trained on lesion-shaped regions
#   ARM=augment   ImaginEM only, with simulated scanner variation (data.augment=true:
#                 contrast, bias field, thick slices, blur, noise; diffusion.patches)
#   ARM=random    ImaginEM only; a quarter of the regions are `random` blobs across lesion
#                 borders (diffusion.patches), the other kinds keep their relative shares, so
#                 shrinkage-like and thick-growth layouts are trained (compare with control)
#   ARM=thick     ImaginEM only; half of the shell (rim) regions as in control (0.8-2.5 mm), half
#                 deep shells (2.5-5 mm, at most 0.8 x the lesion's inner radius) on lesions
#                 drawn by volume, so the grown shells of the follow-up simulation (up to
#                 ~5 mm) are trained (diffusion.patches RIM; compare with control)
# Both start from the same checkpoint, optimiser state and learning-rate schedule (the run
# resumes at step 120000 with train.steps = 120000 + EXTRA), so only the data differ.
#   ARM=control sbatch slurm/12_finetune_multisite.sbatch
#   ARM=multisite sbatch slurm/12_finetune_multisite.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
ARM="${ARM:?set ARM=control, multisite, transplant, augment, random or thick}"
EXTRA="${EXTRA:-40000}"
START="${START:-$RUNS/inpaint3d/step_120000.pt}"
case "$ARM" in
  control) DATA="$CACHE" ;;
  multisite) DATA="${COMBINED:-$LUSTRE/combined_cache}" ;;
  augment) DATA="$CACHE"; AUG=true ;;
  transplant) DATA="$CACHE"
    KINDP="{lesion: 0.40, rim: 0.35, healthy: 0.10, transplant: 0.15}" ;;
  random) DATA="$CACHE"
    KINDP="{lesion: 0.30, rim: 0.2625, healthy: 0.1875, random: 0.25}" ;;
  thick) DATA="$CACHE"; RIM="{big_p: 0.5, deep: [2.5, 5.0], fit: 0.8}" ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
OUT="$RUNS/inpaint3d_ft_$ARM"
mkdir -p "$OUT"
[[ -f "$OUT/last.pt" ]] || cp "$START" "$OUT/last.pt"   # resume point (step 120000)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEM" -gt 60000 ]; then BATCH=4; ACCUM=1; else BATCH=2; ACCUM=2; fi
echo "arm $ARM | data $DATA | from $START | +$EXTRA steps | batch $BATCH x accum $ACCUM"
uv run --extra dl python -I scripts/training/train_inpainting.py --config configs/inpaint3d.yaml --set \
  data.cache="$DATA" data.splits="$DATA/splits.json" train.out="$OUT" \
  train.batch=$BATCH train.accum=$ACCUM train.steps=$((120000 + EXTRA)) train.workers=30 \
  data.augment="${AUG:-false}" ${KINDP:+"data.kind_p=$KINDP"} ${RIM:+"data.rim=$RIM"}
