#!/bin/bash
#SBATCH -J synthsel-msr-train
#SBATCH -p medium
#SBATCH --qos=medium
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x-%j.out
# MSRepaint-style synthesis comparison, step 3 (GPU): train LST-AI's network (its own training
# code, from scratch, FLAIR + T1) on one arm, then test it (scripts/msrepaint/msr_evaluate.py).
#   for a in isbi carvemix carvemix_h synth_carve synth_dict; do for s in 0 1 2; do
#     ARM=$a SEED=$s sbatch slurm/22_msr_train.sbatch; done; done
# Every arm sees the same number of training volumes (SAMPLES), whatever its size:
# epochs = ceil(SAMPLES / cases). Batch 1: whole 192x224x192 volumes in batches of 2 do not fit
# on a 40 GB A100 (out of memory). SMOKE=1: 20 volumes, to check memory and the pipeline.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
MSR="${MSR:-$LUSTRE/msr}"; MNI="$MSR/mni"
SPACE="${SPACE:-mni}"
ARM="${ARM:?set ARM=isbi, carvemix, carvemix_h, synth_carve or synth_dict}"; SEED="${SEED:-0}"
if [[ "$SPACE" == native ]]; then
  DIR="$MSR/native"; ARMS="$MSR/arms_native"; RUNS="$MSR/runs_native"; RES="$RESULTS/msr_native"
else
  DIR="$MNI"; ARMS="$MSR/arms"; RUNS="$MSR/runs"; RES="$RESULTS/msr"
fi
case "$ARM" in isbi) DATA="$DIR/isbi" ;; *) DATA="$ARMS/$ARM" ;; esac
SAMPLES="${SAMPLES:-60000}"; BATCH="${BATCH:-1}"; [[ "${SMOKE:-0}" == 1 ]] && SAMPLES=20
N=$(find "$DATA" -name "*_flair.nii.gz" | wc -l)
EPOCHS=$(( (SAMPLES + N - 1) / N ))
NAME="${ARM}_s${SEED}"; [[ "${SMOKE:-0}" == 1 ]] && NAME="smoke_$NAME"
OUT="$RUNS/$NAME"
echo "arm $ARM | space $SPACE | $N cases | $EPOCHS epochs (~$SAMPLES volumes, batch $BATCH) | seed $SEED | out $OUT"
source "$LUSTRE/venvs/lst/bin/activate"
LST="$HOME/opt/LST-AI/training"
PYTHONPATH="$LST" python -m lst_training.train --train-data "$DATA" --shape 192 224 192 \
  --in-channels 2 --epochs "$EPOCHS" --batch-size "$BATCH" --amp --seed "$SEED" --workers 16 \
  --out-dir "$OUT" --name "$NAME"
CK=$(ls "$OUT"/UNet3D_MS_final_*.pt)
PYTHONPATH="$LST:$PWD/src" python scripts/msrepaint/msr_evaluate.py --checkpoints "$CK" \
  --tests "$DIR/openms" "$DIR/mslesseg_test" "$DIR/imaginem_test" --out "$RES/$NAME"
