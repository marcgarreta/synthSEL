#!/bin/bash
#SBATCH -J synthsel-smoke
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# 300 steps at full size (batch 2 x 2 accumulation, as on a 40 GB A100): checks GPU memory
# (printed per log line) and speed (s/step) before the long run.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
uv run --extra dl python -I scripts/training/train_inpainting.py --config configs/inpaint3d.yaml --set \
  data.cache="$CACHE" data.splits="$CACHE/splits.json" train.out="$RUNS/smoke" \
  train.steps=300 train.log_every=50 train.val_every=300 train.val_batches=5 \
  train.ckpt_every=300 train.workers=30
