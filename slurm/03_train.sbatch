#!/bin/bash
#SBATCH -J synthsel-train
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 1-00:00:00
#SBATCH --qos=medium
#SBATCH -o logs/%x-%j.out
# Main training run. Resumes from $RUNS/inpaint3d/last.pt, so it can be chained:
#   j=$(sbatch --parsable slurm/03_train.sbatch)
#   sbatch --dependency=afterany:$j slurm/03_train.sbatch     # continues where it stopped
# 1-day walltime schedules faster than 3 days on a busy cluster; chain 2-3 jobs.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu

# Effective batch 4 on any A100: 80 GB -> batch 4; 40 GB -> batch 2 x 2 accumulation
# (batch 4 needs > 38 GB: the 40 GB smoke test ran out of memory).
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEM" -gt 60000 ]; then BATCH=4; ACCUM=1; else BATCH=2; ACCUM=2; fi
STEPS="${STEPS:-120000}"
echo "GPU memory ${MEM} MiB -> batch $BATCH x accum $ACCUM, $STEPS steps"

uv run --extra dl python -I scripts/training/train_inpainting.py --config configs/inpaint3d.yaml --set \
  data.cache="$CACHE" data.splits="$CACHE/splits.json" train.out="$RUNS/inpaint3d" \
  train.batch=$BATCH train.accum=$ACCUM train.steps=$STEPS train.workers=30
