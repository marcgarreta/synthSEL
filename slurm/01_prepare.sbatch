#!/bin/bash
#SBATCH -J synthsel-prepare
#SBATCH -p short
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# CPU only: z-score, crop and cache all ImaginEM pairs (~13 GB) and write the splits.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
# VOXEL=1.0 resamples to 1 mm isotropic; unset keeps the native grid.
uv run python -I scripts/data/prepare_imaginem.py --root "$DATA_ROOT" --cache "$CACHE" --workers 30 \
  ${VOXEL:+--voxel "$VOXEL"}
