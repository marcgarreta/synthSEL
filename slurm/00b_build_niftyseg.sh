#!/bin/bash
#SBATCH -J synthsel-niftyseg-build
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Build NiftySeg (seg_FillLesions, Prados et al. 2016) once on FT3, into ~/opt/niftyseg, the
# first place scripts look for it (synthsel.dynamics.published.find_fill_lesions).
# Same upstream commit as the local macOS build (e7404b9); no patches.
#   sbatch slurm/00b_build_niftyseg.sh        # or: bash slurm/00b_build_niftyseg.sh
set -eo pipefail
PREFIX="${PREFIX:-$HOME/opt/niftyseg}"
SRC="${SRC:-${LUSTRE:-$HOME}/niftyseg-src}"
if command -v module >/dev/null 2>&1; then
  module load cmake 2>/dev/null || true
  module load gcc 2>/dev/null || true
fi
command -v cmake >/dev/null || { echo "ERROR: cmake not found (try: module avail cmake)"; exit 1; }
command -v g++ >/dev/null || { echo "ERROR: g++ not found (try: module avail gcc)"; exit 1; }
[[ -d "$SRC/.git" ]] || git clone https://github.com/KCL-BMEIS/NiftySeg.git "$SRC"
git -C "$SRC" checkout e7404b9
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=ON \
  -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$SRC/build" -j "${SLURM_CPUS_PER_TASK:-8}"
cmake --install "$SRC/build"
test -x "$PREFIX/bin/seg_FillLesions" && echo "OK: $PREFIX/bin/seg_FillLesions"
