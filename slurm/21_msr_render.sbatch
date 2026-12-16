#!/bin/bash
#SBATCH -J synthsel-msr-render
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%A_%a.out
# MSRepaint-style synthesis comparison, step 2 (GPU): synthSEL-rendered arms, split in shards.
#   ARM=synth_carve sbatch --array=0-7 slurm/21_msr_render.sbatch   # arm 3 (needs step 1)
#   ARM=synth_dict  sbatch --array=0-7 slurm/21_msr_render.sbatch   # arm 4
#   SPACE=native ...: the native-space sets of 20_msr_prepare.sbatch
# Finished cases are skipped, so a shard that ran out of time is simply resubmitted.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
MSR="${MSR:-$LUSTRE/msr}"; MNI="$MSR/mni"
SPACE="${SPACE:-mni}"
ARM="${ARM:?set ARM=synth_carve or synth_dict}"
CKPT="${CKPT:-$LUSTRE/synthsel_runs_1mm/inpaint3d/step_120000.pt}"
SHARDS="${SLURM_ARRAY_TASK_COUNT:-1}"; SHARD="${SLURM_ARRAY_TASK_ID:-0}"
if [[ "$SPACE" == native ]]; then
  DIR="$MSR/native"; ARMS="$MSR/arms_native"; DICT=(--warped-dictionary "$DIR/dictionary")
else
  DIR="$MNI"; ARMS="$MSR/arms"; DICT=(--dictionary "$MNI/imaginem_train" "$MNI/mslesseg_train")
fi
echo "arm $ARM | space $SPACE | shard $SHARD/$SHARDS | checkpoint $CKPT"
uv run --extra dl python -I scripts/msrepaint/msr_make_arms.py "$ARM" --isbi "$DIR/isbi" \
  --lemon "$DIR/lemon" "${DICT[@]}" \
  --out "$ARMS" --checkpoint "$CKPT" --per-space "${PER_SPACE:-200}" \
  --shard "$SHARD" --shards "$SHARDS" ${MSR_EXTRA:-}
