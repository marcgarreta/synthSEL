#!/bin/bash
#SBATCH -J synthsel-filling
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
# Lesion filling against a lesion-free reference (scripts/evaluation/evaluate_filling.py): FSL, NiftySeg,
# FastSurfer-LIT and synthSEL on one test set per job, all methods on the same GPU node.
# Installed once on the login node: FSL (`LIT=0 bash scripts/data/setup_external_fillers.sh`),
# NiftySeg (slurm/00b_build_niftyseg.sh), neuroLIT (~/opt/lit-venv).
# BrainWeb and LEMON cases are built locally and copied first:
#   rsync -a data/interim/filling/ ft3.cesga.es:'$LUSTRE'/filling/
#   SET=imaginem sbatch slurm/19_filling.sbatch
#   SET=lemon    sbatch slurm/19_filling.sbatch
#   SET=brainweb METHODS=lit sbatch slurm/19_filling.sbatch
# Optional: CASES (case folder), OUT (results folder), EXTRA (more evaluate_filling.py options,
# e.g. "--samples 4" or "--resample 2"), e.g. the RePaint-resampling variant:
#   SET=imaginem METHODS="synthsel synthsel_t1" EXTRA="--resample 2" \
#     OUT='$RESULTS'/filling_resample2/imaginem sbatch slurm/19_filling.sbatch
# Writes $RESULTS/filling/$SET/<method>/ (one subfolder per method, so methods may be run in
# separate jobs into the same folder).
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
SET="${SET:?set SET to imaginem, brainweb or lemon}"
CKPT="${CKPT:-$RUNS/inpaint3d/step_120000.pt}"
LIMIT="${LIMIT:-30}"
if [[ $SET == imaginem ]]; then
  METHODS="${METHODS:-unfilled floor fsl niftyseg lit synthsel synthsel_t1}"
  src=(--cache "$CACHE" --limit "$LIMIT")
else
  METHODS="${METHODS:-unfilled fsl niftyseg lit synthsel synthsel_t1}"
  src=(--cases "${CASES:-$LUSTRE/filling/$SET}")
fi
echo "set $SET | methods $METHODS | checkpoint $CKPT"
uv run --extra dl python -I scripts/evaluation/evaluate_filling.py "$SET" "${src[@]}" --checkpoint "$CKPT" \
  --methods $METHODS --out "${OUT:-$RESULTS/filling/$SET}" ${EXTRA:-}
