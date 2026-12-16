#!/bin/bash
#SBATCH -J patient-series
#SBATCH -p interactive
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Render the pairs of one ImaginEM test patient for the longitudinal figure
# (scripts/figures/plot_patient_series.py --render-only); plot locally with --plot-only.
#   PATIENT=MSVIS_095 sbatch slurm/drago/patient_series.sbatch
# Data: $LUSTRE/imaginem_cache_fig (the patient's cached pairs + splits.json).
source "${SLURM_SUBMIT_DIR:-.}/slurm/drago/env.sh"
require_gpu
set -eo pipefail
PATIENT="${PATIENT:-MSVIS_095}"
uv run --extra dl python -I scripts/figures/plot_patient_series.py --render-only --patient "$PATIENT" \
  --cache "$LUSTRE/imaginem_cache_fig" --checkpoint "$RUNS/inpaint3d/step_120000.pt" \
  --render-dir "$HOME/synthSEL/results_drago/patient_series/$PATIENT"
