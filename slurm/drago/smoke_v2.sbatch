#!/bin/bash
#SBATCH -J v2-smoke
#SBATCH -p interactive
#SBATCH --gres=gpu:l40:2
#SBATCH -c 24
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
# synthSEL v2 smoke test on the free L40 node, public data only (MSLesSeg, no patient data):
#   1. torch sees the GPUs (CUDA wheel vs driver)
#   2. one GPU, full-size model, batch 2 and 4: memory and s/step
#   3. two GPUs with DDP (torchrun): runs, saves a checkpoint, resumes from it
# Needs $LUSTRE/mslesseg_cache (slurm/drago/sync_data.sh mslesseg).
#   sbatch slurm/drago/smoke_v2.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/drago/env.sh"
require_gpu
set -eo pipefail
DATA="$LUSTRE/mslesseg_cache"
SPLITS="$LUSTRE/smoke_splits.json"
# MSLesSeg has no validation split: hold out 8 training scans for the smoke test only
uv run python -I - "$DATA/splits.json" "$SPLITS" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
json.dump({"train": s["train"][8:], "val": s["train"][:8], "test": s["test"]},
          open(sys.argv[2], "w"))
PY
COMMON=(data.cache="$DATA" data.splits="$SPLITS" "data.source_p={MSL: 1.0}" train.workers=10
        train.log_every=10 train.val_every=40 train.val_batches=4 train.ckpt_every=40
        train.warmup=10)
for B in 2 4; do
  OUT="$RUNS/smoke_v2_b$B"; rm -rf "$OUT"
  echo "== 1 GPU, batch $B"
  CUDA_VISIBLE_DEVICES=0 uv run --extra dl python -I scripts/training/train_inpainting.py \
    --config configs/inpaint3d_v2.yaml --set "${COMMON[@]}" train.batch=$B train.steps=60 \
    train.out="$OUT" || echo "batch $B failed (out of memory?)"
done
OUT="$RUNS/smoke_v2_ddp"; rm -rf "$OUT"
echo "== 2 GPUs (DDP), batch 2 per GPU, 80 steps, then resume to 120"
for S in 80 120; do
  uv run --extra dl torchrun --standalone --nproc-per-node 2 scripts/training/train_inpainting.py \
    --config configs/inpaint3d_v2.yaml --set "${COMMON[@]}" train.batch=2 train.steps=$S \
    train.out="$OUT"
done
tail -3 "$OUT/log.csv"
uv run --extra dl python -I - "$OUT/last.pt" <<'PY'
import sys, torch
from synthsel.diffusion.inpaint import load_model
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert ck["step"] == 120 and not any(".module." in k for k in ck["model"]), "bad checkpoint"
load_model(sys.argv[1], "cuda")  # the evaluation scripts can read it
print("checkpoint OK: step", ck["step"])
PY
echo "smoke test OK"
