#!/bin/bash
#SBATCH -J synthsel-tls
#SBATCH -p short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# TimeLesSeg (Caselles-Ballester et al., 2026) on synthetic follow-ups with known change and on
# the real ImaginEM test pairs, then the comparison with the known change.
#   SIM_TAGS="final120k_pv final120k_grow05" sbatch slurm/08_timelesseg.sbatch
# Needs TimeLesSeg installed once on the login node (see slurm/README.md):
#   $LUSTRE/tools/TimeLesSeg (repository + weights) and $LUSTRE/tools/tls-venv (Python, torch)
# Options: SIM_TAGS (folders under $SIM), RENDER (default "heuristic diffusion"),
#          REAL=0 to skip the real pairs, CONTRASTS (default "flair").
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
set -eo pipefail
TLS_REPO="${TLS_REPO:-$LUSTRE/tools/TimeLesSeg}"
TLS_PY="${TLS_VENV:-$LUSTRE/tools/tls-venv}/bin/python"
OUT="${OUT:-$LUSTRE/timelesseg}"
SIM_TAGS="${SIM_TAGS:-final120k_pv}"
RENDER="${RENDER:-heuristic diffusion}"
CONTRASTS="${CONTRASTS:-flair}"
nvidia-smi --query-gpu=name,memory.total --format=csv
"$TLS_PY" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__)"

for TAG in $SIM_TAGS; do
  # shellcheck disable=SC2086
  "$TLS_PY" -I scripts/run_timelesseg.py --tls "$TLS_REPO" --contrasts $CONTRASTS \
    synthetic --sim "$SIM/$TAG" --render $RENDER --out "$OUT/$TAG"
  uv run python -I scripts/evaluate_timelesseg.py synthetic --sim "$SIM/$TAG" \
    --pred "$OUT/$TAG" --out "$RESULTS/timelesseg_$TAG"
done

if [[ "${REAL:-1}" == 1 ]]; then
  PAIRS=$(uv run python -c "import json; print(','.join(json.load(open('$CACHE/splits.json'))['test']))")
  # shellcheck disable=SC2086
  "$TLS_PY" -I scripts/run_timelesseg.py --tls "$TLS_REPO" --contrasts $CONTRASTS \
    real --raw "$DATA_ROOT" --pairs "$PAIRS" --out "$OUT/real"
  uv run python -I scripts/evaluate_timelesseg.py real --raw "$DATA_ROOT" --pairs "$PAIRS" \
    --pred "$OUT/real" --out "$RESULTS/timelesseg_real"
fi
