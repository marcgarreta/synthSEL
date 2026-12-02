#!/bin/bash
# One-time setup on the FT3 login node: uv, Python and the environment (with CUDA torch).
#   bash slurm/00_setup.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv sync --extra dl --group dev
uv run --extra dl python -c "import torch, synthsel; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
uv run --extra dl python -m pytest -q tests/test_evolution.py tests/test_diffusion.py
echo "setup ok; raw data expected at $DATA_ROOT"
