#!/bin/bash
#SBATCH -J synthsel-isbi-lemon
#SBATCH --qos=medium
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 16:00:00
#SBATCH -o logs/%x-%j.out
# ISBI 2015 and LEMON experiments with one generator checkpoint (all test only).
#   A1 cross-sectional inpainting accuracy on ISBI (lesion, rim, healthy) and on LEMON
#      (healthy only, FLAIR only: LEMON has no T1 on the FLAIR grid)
#   A3 lesion insertion into LEMON healthy brains (heuristic, CarveMix, diffusion; donors from
#      ImaginEM train) and realism against real ImaginEM new lesions
#   A4 every trained cross-sectional segmenter ($XS runs) tested on ISBI, against each rater
#   B2 paired realism on ISBI: new lesions between consecutive time points rendered on the
#      earlier scan and compared with the later one
# The caches are built locally (HD-BET for LEMON runs on the Mac) and copied first:
#   rsync -a data/interim/{isbi_cache,isbi_cache_r2,lemon_cache} ft3.cesga.es:'$LUSTRE'/
#   CKPT=$RUNS/inpaint3d/step_120000.pt TAG=final1mm sbatch slurm/17_isbi_lemon.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
require_gpu
set -eo pipefail
CKPT="${CKPT:?set CKPT}"
TAG="${TAG:?set TAG}"
NL="${NL:-$LUSTRE/newlesion}"
XS="${XS:-$LUSTRE/crosssec}"
ISBI_RAW="${ISBI_RAW:-$LUSTRE/isbi2015/raw/training}"
N_EXT="${N_EXT:-150}"
py() { uv run --extra dl python -I "$@"; }

# A4 cases (CPU): one test set per ISBI rater
for r in 1 2; do
  c="$LUSTRE/isbi_cache"; [[ $r == 2 ]] && c="$LUSTRE/isbi_cache_r2"
  [[ -d "$XS/isbi_r$r" ]] || py scripts/synthesis/make_crosssec_cases.py scans --cache "$c" --split test \
    --out "$XS/isbi_r$r"
done
# A3 cases: heuristic and CarveMix on CPU in the background, diffusion on the GPU
for r in heuristic carvemix; do
  py scripts/synthesis/make_newlesion_cases.py synth --render "$r" --cache "$LUSTRE/lemon_cache" \
    --split test --bank-cache "$CACHE" --out "$NL/lemon_$r" &
done
# A1
py scripts/evaluation/evaluate_inpainting.py --cache "$LUSTRE/isbi_cache" --split test --checkpoint "$CKPT" \
  --n "$N_EXT" --out "$RESULTS/inpainting_${TAG}_isbi"
py scripts/evaluation/evaluate_inpainting.py --cache "$LUSTRE/lemon_cache" --split test --checkpoint "$CKPT" \
  --n "$N_EXT" --kinds healthy --flair-only --out "$RESULTS/inpainting_${TAG}_lemon"
# B2
py scripts/evaluation/evaluate_real_change.py isbi --raw "$ISBI_RAW" --checkpoint "$CKPT" \
  --out "$RESULTS/real_change_${TAG}/isbi"
# A3
py scripts/synthesis/make_newlesion_cases.py synth --render diffusion --cache "$LUSTRE/lemon_cache" \
  --split test --bank-cache "$CACHE" --checkpoint "$CKPT" --out "$NL/lemon_diffusion"
wait
py scripts/evaluation/evaluate_insertion.py --cache "$CACHE" --out "$RESULTS/insertion_${TAG}_lemon" \
  --cases heuristic="$NL/lemon_heuristic" carvemix="$NL/lemon_carvemix" \
          diffusion="$NL/lemon_diffusion"
# A4: every finished cross-sectional arm
for ck in "$RUNS"/crosssec/xs_*/last.pt; do
  [[ -f "$ck" ]] || continue
  name=$(basename "$(dirname "$ck")")
  for r in 1 2; do
    py scripts/evaluation/evaluate_newlesion.py --checkpoint "$ck" --cases "$XS/isbi_r$r" \
      --out "$RESULTS/crosssec/$name/isbi_r$r" --save-pred 0
  done
done
