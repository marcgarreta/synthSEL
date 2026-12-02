#!/bin/bash
#SBATCH -J synthsel-smoke
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# 300 steps at full size: checks GPU memory (printed per log line) and speed (s/step) before
# the long run. If it runs out of memory on a 40 GB A100, use train.batch=2.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --extra dl python -I scripts/train_inpainting.py --config configs/inpaint3d.yaml --set \
  data.cache="$CACHE" data.splits="$CACHE/splits.json" train.out="$RUNS/smoke" \
  train.steps=300 train.log_every=50 train.val_every=300 train.val_batches=5 \
  train.ckpt_every=300 train.workers=14
