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
nvidia-smi --query-gpu=name,memory.total --format=csv

# 80 GB A100 -> batch 4; 40 GB -> batch 2 (same number of patches seen: steps doubled)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEM" -gt 60000 ]; then BATCH=4; STEPS=120000; else BATCH=2; STEPS=240000; fi
echo "GPU memory ${MEM} MiB -> batch $BATCH, $STEPS steps"

uv run --extra dl python -I scripts/train_inpainting.py --config configs/inpaint3d.yaml --set \
  data.cache="$CACHE" data.splits="$CACHE/splits.json" train.out="$RUNS/inpaint3d" \
  train.batch=$BATCH train.steps=$STEPS train.workers=30
