#!/bin/bash
#SBATCH -J synthsel-xsdiff
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Cross-sectional test, step 2 (GPU): diffusion versions 1-3 of the 25 % subset (same masks as
# the heuristic and CarveMix versions of the same seed), then the cross-sectional diffusion
# cases (versions 0-3). Run after 14_crosssec_cases (it writes the subset list).
#   CKPT defaults to the 120k model used by every other result.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
NL="${NL:-$LUSTRE/newlesion}"
XS="${XS:-$LUSTRE/crosssec}"
CKPT="${CKPT:-$RUNS/inpaint3d/step_120000.pt}"
echo "checkpoint $CKPT"
for s in 1 2 3; do
  uv run --extra dl python -I scripts/synthesis/make_newlesion_cases.py synth --render diffusion \
    --checkpoint "$CKPT" --split train --cache "$CACHE" --seed "$s" --only "$XS/real25.txt" \
    --out "$NL/synth_diffusion_s$s"
done
uv run python -I scripts/synthesis/make_crosssec_cases.py synth --cache "$CACHE" --only "$XS/real25.txt" \
  --out "$XS/synth_diffusion" --from "$NL/synth_diffusion" "$NL/synth_diffusion_s1" \
  "$NL/synth_diffusion_s2" "$NL/synth_diffusion_s3"
echo "synth_diffusion: $(ls "$XS/synth_diffusion" | wc -l) cases"
