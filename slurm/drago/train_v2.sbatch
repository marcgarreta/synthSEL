#!/bin/bash
#SBATCH -J v2-train
#SBATCH -p gpu
#SBATCH --gres=gpu:h200:4
#SBATCH -c 48
#SBATCH --mem=480G
#SBATCH -t 3-00:00:00
#SBATCH -o logs/%x-%j.out
# synthSEL v2 training on Drago H200s (docs/plan_drago_2026-12-11.md). One change per run:
#   RUN=R1  v2 recipe only: Min-SNR, batch 8 per GPU x GPUs, more patches; v1 regions, ImaginEM
#   RUN=R2  R1 + transplant regions (real lesion shapes filled with healthy tissue), ImaginEM
#   RUN=R3  R2 + MSLesSeg and healthy LEMON (combined cache, source_p of the config)
# Resumes from $RUNS/inpaint3d_v2_$RUN/last.pt, so a stopped job is simply resubmitted:
#   RUN=R3 sbatch slurm/drago/train_v2.sbatch
#   RUN=R1 sbatch --gres=gpu:h200:2 -c 24 --mem=240G slurm/drago/train_v2.sbatch   # 2 GPUs
# STEPS (default: the config's) and BATCH (per GPU) override the config, e.g. after the smoke
# test. With fewer GPUs, raise STEPS so every run sees the same number of patches.
source "${SLURM_SUBMIT_DIR:-.}/slurm/drago/env.sh"
require_gpu
set -eo pipefail
RUN="${RUN:?set RUN=R1, R2 or R3}"
NGPU="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
SET=()
case "$RUN" in
  R1) DATA="$CACHE"
      SET+=("data.kind_p={lesion: 0.4, rim: 0.35, healthy: 0.25}" "data.source_p=null") ;;
  R2) DATA="$CACHE"; SET+=("data.source_p=null") ;;
  R3) DATA="${COMBINED:-$LUSTRE/combined_cache_v2}" ;;
  *) echo "unknown RUN $RUN"; exit 1 ;;
esac
[[ -n "$STEPS" ]] && SET+=(train.steps="$STEPS")
[[ -n "$BATCH" ]] && SET+=(train.batch="$BATCH")
OUT="$RUNS/inpaint3d_v2_$RUN"
echo "run $RUN | data $DATA | $NGPU GPUs | out $OUT | ${SET[*]}"
uv run --extra dl torchrun --standalone --nproc-per-node "$NGPU" scripts/training/train_inpainting.py \
  --config configs/inpaint3d_v2.yaml --set data.cache="$DATA" data.splits="$DATA/splits.json" \
  train.out="$OUT" train.workers=$(( ${SLURM_CPUS_PER_TASK:-48} / NGPU - 2 )) "${SET[@]}"
