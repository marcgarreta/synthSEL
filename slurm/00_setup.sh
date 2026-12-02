#!/bin/bash
# One-time setup on the FT3 login node: uv, Python and the environment (with CUDA torch).
#   bash slurm/00_setup.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv sync --extra dl --group dev

# NiftySeg (seg_FillLesions, Prados et al. 2016) for the "published" renderer
if [ ! -x "$HOME/opt/niftyseg/bin/seg_FillLesions" ]; then
  module load cmake 2>/dev/null || true
  mkdir -p "$HOME/opt" && cd "$HOME/opt"
  [ -d NiftySeg ] || git clone --depth 1 https://github.com/KCL-BMEIS/NiftySeg.git
  mkdir -p NiftySeg-build && cd NiftySeg-build
  cmake ../NiftySeg -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/opt/niftyseg" \
        -DUSE_OPENMP=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > cmake.log
  make -j8 > make.log && make install > install.log
  cd "$REPO"
fi
"$HOME/opt/niftyseg/bin/seg_FillLesions" --version
uv run --extra dl python -c "import torch, synthsel; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
uv run --extra dl python -m pytest -q tests/test_evolution.py tests/test_diffusion.py \
  tests/test_copy_paste.py tests/test_published.py
echo "setup ok; raw data expected at $DATA_ROOT"
