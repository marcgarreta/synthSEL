#!/bin/bash
#SBATCH -J synthsel-xscases
#SBATCH -p short
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Cross-sectional test, step 1 (CPU; docs/design_cross_sectional.md): real and external cases,
# the 25 % patient subset, and synthetic versions 1-3 of the heuristic and CarveMix renderers
# for the subset (version 0 = the existing new-lesion cases). Diffusion versions: 15_*.
# Needs the caches of 11_prepare_multisite (Open MS cross-sectional, MSLesSeg).
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
set -eo pipefail
NL="${NL:-$LUSTRE/newlesion}"
XS="${XS:-$LUSTRE/crosssec}"
xs() { uv run python -I scripts/synthesis/make_crosssec_cases.py "$@"; }
nl() { uv run python -I scripts/synthesis/make_newlesion_cases.py "$@" --cache "$CACHE"; }

xs subset --cache "$CACHE" --fraction 0.25 --seed 0 --out "$XS/real25.txt"
xs real --cache "$CACHE" --split train --out "$XS/real" &
xs real --cache "$CACHE" --split val --out "$XS/real_val" &
xs real --cache "$CACHE" --split test --out "$XS/real_test" &
xs scans --cache "$LUSTRE/openms_cross_cache" --split test --out "$XS/openms" &
xs scans --cache "$LUSTRE/mslesseg_cache" --split test --out "$XS/mslesseg" &
for r in heuristic carvemix; do
  for s in 1 2 3; do
    nl synth --render "$r" --split train --seed "$s" --only "$XS/real25.txt" \
      --out "$NL/synth_${r}_s$s" &
  done
done
wait
for r in heuristic carvemix; do
  xs synth --cache "$CACHE" --only "$XS/real25.txt" --out "$XS/synth_$r" \
    --from "$NL/synth_$r" "$NL/synth_${r}_s1" "$NL/synth_${r}_s2" "$NL/synth_${r}_s3"
done
for d in real real_val real_test openms mslesseg synth_heuristic synth_carvemix; do
  echo "$d: $(ls "$XS/$d" | wc -l) cases"
done
