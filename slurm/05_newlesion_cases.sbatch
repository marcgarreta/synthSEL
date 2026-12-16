#!/bin/bash
#SBATCH -J synthsel-nlcases
#SBATCH -p short
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# CPU only: new-lesion cases from real ImaginEM pairs (train/val/test) and synthetic follow-ups
# of the training baselines with the training-free renderers (heuristic, CarveMix).
# The diffusion cases need a GPU: slurm/05b_newlesion_diffusion.sbatch.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
set -eo pipefail
NL="${NL:-$LUSTRE/newlesion}"
mk() { uv run python -I scripts/synthesis/make_newlesion_cases.py "$@" --cache "$CACHE"; }

mk real --split train --out "$NL/real" &
mk real --split val --out "$NL/real_val" &
mk real --split test --out "$NL/real_test" &
for i in 0 1 2 3; do
  mk synth --render heuristic --split train --shard "$i/4" --out "$NL/synth_heuristic" &
  mk synth --render carvemix --split train --shard "$i/4" --out "$NL/synth_carvemix" &
done
wait
for d in real real_val real_test synth_heuristic synth_carvemix; do
  echo "$d: $(ls "$NL/$d" | wc -l) cases"
done
