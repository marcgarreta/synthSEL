#!/bin/bash
#SBATCH -J synthsel-xstrain
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Cross-sectional test, step 3 (GPU): train one arm, then test it on real scans.
#   for a in real real25 real25_heuristic real25_carvemix real25_diffusion; do
#     for s in 0 1 2; do ARM=$a SEED=$s sbatch slurm/16_crosssec_train.sbatch; done; done
# Arms: real (all 241 training scans), real25 (25 % of the patients, fixed subset seed 0),
# real25_<renderer> (real25 + 4 synthetic versions of each of its scans). SEED changes only the
# network initialisation and patch sampling, not the subset. Same U-Net, steps and
# augmentation as the new-lesion test, 1 input channel (FLAIR).
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
XS="${XS:-$LUSTRE/crosssec}"
ARM="${ARM:?set ARM}"
case "$ARM" in
  real) TRAIN=(--train "$XS/real") ;;
  real25) TRAIN=(--train "$XS/real" --fraction 0.25 --subset-seed 0) ;;
  real25_*) TRAIN=(--train "$XS/real" --fraction 0.25 --subset-seed 0 \
                   --add "$XS/synth_${ARM#real25_}") ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
SEED="${SEED:-0}"
NAME="xs_${ARM}_s$SEED"
OUT="$RUNS/crosssec/$NAME"
echo "arm $ARM seed $SEED: ${TRAIN[*]}"
uv run --extra dl python -I scripts/training/train_newlesion.py "${TRAIN[@]}" --out "$OUT" \
  --set data.val="$XS/real_val" train.workers=30 train.seed="$SEED" ${STEPS:+train.steps=$STEPS}
for TEST in real_test openms mslesseg; do
  uv run --extra dl python -I scripts/evaluation/evaluate_newlesion.py --checkpoint "$OUT/last.pt" \
    --cases "$XS/$TEST" --out "$RESULTS/crosssec/$NAME/$TEST" --save-pred 0
done
