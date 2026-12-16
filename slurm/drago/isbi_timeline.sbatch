#!/bin/bash
#SBATCH -J isbi-timeline
#SBATCH -p interactive
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Render the real-vs-synthSEL timeline of one ISBI 2015 patient (scripts/figures/plot_isbi_timeline.py
# --render-only); plot locally with --plot-only.  PATIENT=training02 sbatch slurm/drago/isbi_timeline.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/drago/env.sh"
require_gpu
set -eo pipefail
PATIENT="${PATIENT:-training02}"
uv run --extra dl python -I scripts/figures/plot_isbi_timeline.py --render-only --patient "$PATIENT" \
  --raw "$LUSTRE/filling_raw/isbi/training" --checkpoint "$RUNS/inpaint3d/step_120000.pt" \
  --out "$HOME/synthSEL/results_drago/isbi_timeline_$PATIENT.npz"
