#!/bin/bash
#SBATCH -J msr-render
#SBATCH -p interactive
#SBATCH --gres=gpu:l40:1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%A_%a.out
# MSRepaint-style synthesis comparison, step 2 on Drago's free L40 node (CESGA's GPU queue was
# full): the two synthSEL arms, both rendered by every task, split in shards (one per GPU).
#   sbatch --array=0-1 slurm/drago/msr_render.sbatch
# 100 cases per anatomical space (500 per arm; the CarveMix arm on CESGA uses the same 500 masks)
# and 50 DDIM steps, to finish before the deadline. Finished cases are skipped, so a stopped
# task is simply resubmitted. Needs $LUSTRE/msr (MNI sets, CarveMix plan, regions and labels) and
# the 1 mm checkpoint, copied from the Mac; copy $LUSTRE/msr/arms/synth_* back to CESGA after.
source "${SLURM_SUBMIT_DIR:-.}/slurm/drago/env.sh"
require_gpu
set -eo pipefail
MSR="${MSR:-$LUSTRE/msr}"; MNI="$MSR/mni"
CKPT="${CKPT:-$LUSTRE/synthsel_runs_1mm/inpaint3d/step_120000.pt}"
SHARDS="${SLURM_ARRAY_TASK_COUNT:-1}"; SHARD="${SLURM_ARRAY_TASK_ID:-0}"
for ARM in synth_carve synth_dict; do
  echo "arm $ARM | shard $SHARD/$SHARDS | checkpoint $CKPT | $(date)"
  uv run python -I scripts/msrepaint/msr_make_arms.py "$ARM" --isbi "$MNI/isbi" \
    --lemon "$MNI/lemon" --dictionary "$MNI/imaginem_train" "$MNI/mslesseg_train" \
    --out "$MSR/arms" --checkpoint "$CKPT" --per-space "${PER_SPACE:-100}" \
    --ddim-steps "${DDIM_STEPS:-50}" --shard "$SHARD" --shards "$SHARDS"
done
echo "done $(date): $(ls "$MSR/arms/synth_carve" | wc -l) synth_carve, $(ls "$MSR/arms/synth_dict" | wc -l) synth_dict"
