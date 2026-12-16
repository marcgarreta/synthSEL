#!/bin/bash
#SBATCH -J synthsel-nldiff
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Synthetic follow-ups of the 241 training baselines rendered by the diffusion model (same
# new-lesion masks as 05_newlesion_cases.sbatch). Restartable: finished pairs are skipped, so
# resubmit if it hits the walltime.
#   CKPT=$RUNS/inpaint3d/step_120000.pt sbatch slurm/05b_newlesion_diffusion.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
NL="${NL:-$LUSTRE/newlesion}"
CKPT="${CKPT:-$RUNS/inpaint3d/step_120000.pt}"
echo "checkpoint $CKPT"
uv run --extra dl python -I scripts/synthesis/make_newlesion_cases.py synth --render diffusion \
  --checkpoint "$CKPT" --split train --cache "$CACHE" --out "$NL/synth_diffusion"
echo "synth_diffusion: $(ls "$NL/synth_diffusion" | wc -l) cases"
