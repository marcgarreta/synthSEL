# Drago (CSIC) settings, sourced by slurm/drago/*.sbatch before the shared slurm/env.sh.
# /lustre/scratch-global/$USER exists but is not writable for this account, so data, cache and
# checkpoints live under $HOME (Lustre, 500 GB quota). Submit from the repository root.
export LUSTRE="${LUSTRE:-$HOME/data}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.uv-cache}"
# Drago's GPU driver is 565 (CUDA 12.7): the lock's torch wheel is built for CUDA 13 and cannot
# use it, so the environment carries the same torch version built for CUDA 12.6 (README.md,
# "Environment"). UV_NO_SYNC stops `uv run` from putting the lock's wheel back.
export UV_NO_SYNC=1
export CACHE="${CACHE:-$LUSTRE/imaginem_cache_1mm}"
export RUNS="${RUNS:-$LUSTRE/synthsel_runs}"
export RESULTS="${RESULTS:-${SLURM_SUBMIT_DIR:-$PWD}/results_drago}"
mkdir -p "$LUSTRE"
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/env.sh"
