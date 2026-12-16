#!/bin/bash
#SBATCH -J fill-more
#SBATCH -p interactive
#SBATCH --gres=gpu:l40:1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%j.out
# synthSEL lesion filling on the extra test sets (scripts/evaluation/evaluate_filling.py: msseg2, isbi,
# mslesseg), one sample and the mean of 8. FSL, NiftySeg, FastSurfer-LIT and the
# "unfilled"/"floor" rows run on CESGA with the same case selection.
#   SETS="msseg2" sbatch slurm/drago/filling_more.sbatch
#   SETS="isbi mslesseg" sbatch slurm/drago/filling_more.sbatch
# Data copied to Drago: $LUSTRE/newlesion/msseg2, $LUSTRE/filling_raw/{isbi/training,
# mslesseg} (MSLesSeg: the train/ folder), checkpoint $RUNS/inpaint3d/step_120000.pt.
source "${SLURM_SUBMIT_DIR:-.}/slurm/drago/env.sh"
require_gpu
set -eo pipefail
CKPT="${CKPT:-$RUNS/inpaint3d/step_120000.pt}"
SETS="${SETS:?set SETS}"
METHODS="${METHODS:-synthsel synthsel_t1 synthsel_mean synthsel_t1_mean}"
for s in $SETS; do
  case "$s" in
    msseg2) C="$LUSTRE/newlesion/msseg2" ;;
    isbi) C="$LUSTRE/filling_raw/isbi/training" ;;
    mslesseg) C="$LUSTRE/filling_raw/mslesseg" ;;
    *) echo "unknown set $s"; exit 1 ;;
  esac
  echo "set $s | cases $C | methods $METHODS | checkpoint $CKPT"
  uv run --extra dl python -I scripts/evaluation/evaluate_filling.py "$s" --cases "$C" \
    --checkpoint "$CKPT" --methods $METHODS --out "$RESULTS/filling/$s"
done
