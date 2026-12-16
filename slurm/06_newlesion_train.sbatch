#!/bin/bash
#SBATCH -J synthsel-nltrain
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Train one new-lesion segmentation arm, then evaluate it on real test data.
#   ARM=real sbatch slurm/06_newlesion_train.sbatch
#   for a in real heuristic carvemix diffusion real25 real25_heuristic real25_carvemix \
#            real25_diffusion; do ARM=$a sbatch slurm/06_newlesion_train.sbatch; done
# Arms (training data; every arm trains for the same steps and is tested on real pairs):
#   real              241 real ImaginEM pairs (label 2)            reference
#   heuristic|carvemix|diffusion   241 synthetic follow-ups only   is synthetic data enough?
#   real25            25 % of the real patients                   low-data reference
#   real25_<renderer> 25 % real + all synthetic of that renderer  does synthetic data help?
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
NL="${NL:-$LUSTRE/newlesion}"
ARM="${ARM:?set ARM}"
case "$ARM" in
  real) TRAIN=(--train "$NL/real") ;;
  heuristic|carvemix|diffusion) TRAIN=(--train "$NL/synth_$ARM") ;;
  real25) TRAIN=(--train "$NL/real" --fraction 0.25) ;;
  real25_*) TRAIN=(--train "$NL/real" --fraction 0.25 --add "$NL/synth_${ARM#real25_}") ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
# SEED (default 0) repeats an arm: it changes the training seed and, for real25*, which 25 %
# of the patients are kept. Seeds other than 0 write to <arm>_s<SEED>.
SEED="${SEED:-0}"
NAME="$ARM"; [[ "$SEED" != 0 ]] && NAME="${ARM}_s$SEED"
OUT="$RUNS/newlesion/$NAME"
echo "arm $ARM seed $SEED: ${TRAIN[*]}"

uv run --extra dl python -I scripts/training/train_newlesion.py "${TRAIN[@]}" --out "$OUT" \
  --set data.val="$NL/real_val" train.workers=30 train.seed="$SEED" ${STEPS:+train.steps=$STEPS}

for TEST in real_test msseg2; do
  [[ -d "$NL/$TEST" ]] || { echo "no $NL/$TEST, skipped"; continue; }
  uv run --extra dl python -I scripts/evaluation/evaluate_newlesion.py --checkpoint "$OUT/last.pt" \
    --cases "$NL/$TEST" --out "$RESULTS/newlesion/$NAME/$TEST" --save-pred 3
done
