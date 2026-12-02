# Shared settings for the CESGA FinisTerrae III jobs. Sourced by every sbatch script.
# Edit the paths once here. $LUSTRE is the fast scratch file system on FT3.

export REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"   # the clone you run sbatch from
export DATA_ROOT="${DATA_ROOT:-$REPO/data/raw/imaginem_longitudinal}"   # raw pairs, inside the clone (git-ignored)
export CACHE="${CACHE:-$LUSTRE/imaginem_cache}"                  # written by 01_prepare
export RUNS="${RUNS:-$LUSTRE/synthsel_runs}"                     # checkpoints and logs
export SIM="${SIM:-$LUSTRE/synthsel_sim}"                        # simulated follow-ups
export RESULTS="${RESULTS:-$REPO/results}"                       # small result files (git)

export PATH="$HOME/.local/bin:$PATH"   # uv
export UV_CACHE_DIR="${UV_CACHE_DIR:-$LUSTRE/.uv-cache}"
export PYTHONUNBUFFERED=1
cd "$REPO" || exit 1
mkdir -p "$RUNS" "$SIM" "$RESULTS" logs
