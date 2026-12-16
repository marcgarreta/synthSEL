#!/bin/bash
#SBATCH -J synthsel-isbi-aug
#SBATCH -p medium
#SBATCH --qos=medium
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
# ISBI 2015 scarce-data experiment (scripts/msrepaint/msr_isbi_folds.py): train LST-AI's network (its own
# training code, from scratch, FLAIR + T1) on the sessions of ONE ISBI patient, alone (real) or
# with same-patient CarveMix cases (carvemix) or synthSEL renders of the same masks
# (synth_carve), and test it on the sessions of the other four patients.
#   for p in 01 02 03 04 05; do for a in real carvemix synth_carve; do
#     PAT=ISBI_$p ARM=$a sbatch slurm/23_isbi_aug_train.sbatch; done; done
# Native space (the sets of 20_msr_prepare.sbatch SPACE=native). Every arm sees the same number
# of training volumes (SAMPLES): epochs = ceil(SAMPLES / cases).
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
MSR="${MSR:-$LUSTRE/msr}"
DIR="$MSR/native"; ARMS="$MSR/arms_native"; FOLDS="$MSR/isbi_folds"
PAT="${PAT:?set PAT=ISBI_01 .. ISBI_05}"; ARM="${ARM:?set ARM=real, carvemix or synth_carve}"
SEED="${SEED:-0}"; SAMPLES="${SAMPLES:-15000}"
python3 -I scripts/msrepaint/msr_isbi_folds.py --isbi "$DIR/isbi" --arms "$ARMS" \
  --out "$FOLDS" --patient "$PAT" --arm "$ARM"
DATA="$FOLDS/$PAT/$ARM"
N=$(find "$DATA" -name "*_flair.nii.gz" | wc -l)
EPOCHS=$(( (SAMPLES + N - 1) / N ))
NAME="${PAT}_${ARM}_s${SEED}"
OUT="$MSR/runs_isbi_aug/$NAME"
echo "fold $PAT | arm $ARM | $N cases | $EPOCHS epochs (~$SAMPLES volumes) | seed $SEED | out $OUT"
source "$LUSTRE/venvs/lst/bin/activate"
LST="$HOME/opt/LST-AI/training"
PYTHONPATH="$LST" python -m lst_training.train --train-data "$DATA" --shape 192 224 192 \
  --in-channels 2 --epochs "$EPOCHS" --batch-size 1 --amp --seed "$SEED" --workers 16 \
  --out-dir "$OUT" --name "$NAME"
CK=$(ls "$OUT"/UNet3D_MS_final_*.pt)
PYTHONPATH="$LST:$PWD/src" python scripts/msrepaint/msr_evaluate.py --checkpoints "$CK" \
  --tests "$FOLDS/$PAT/test" --out "$RESULTS/isbi_aug/$NAME"
