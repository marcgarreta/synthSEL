#!/bin/bash
#SBATCH -J synthsel-multisite-prep
#SBATCH -p short
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Multi-site experiment, step 1 (CPU): cache MSLesSeg and Open MS cross-sectional as pseudo-pairs
# and build the combined training cache (ImaginEM train + MSLesSeg train; ImaginEM val/test).
#   MSLesSeg (figshare 10.6084/m9.figshare.27919209) unzipped in $LUSTRE/mslesseg/raw
#   Open MS cross-sectional coregistered_resampled/ copied to $LUSTRE/openms_cross_raw
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
set -eo pipefail
export COMBINED="${COMBINED:-$LUSTRE/combined_cache}"   # ImaginEM ($CACHE) + MSLesSeg train
uv run python -I scripts/data/prepare_scans.py mslesseg --raw "$LUSTRE/mslesseg/raw/MSLesSeg Dataset" \
  --cache "$LUSTRE/mslesseg_cache"
uv run python -I scripts/data/prepare_scans.py openms_cross --raw "$LUSTRE/openms_cross_raw" \
  --cache "$LUSTRE/openms_cross_cache"
uv run python -I scripts/data/prepare_scans.py combine --cache "$COMBINED" \
  --parts "$CACHE" "$LUSTRE/mslesseg_cache"
# smoke test: the training sampler draws lesion, rim and healthy patches from the new scans
uv run --extra dl python -I - <<'PY'
import json, os, collections
from synthsel.diffusion.patches import InpaintPatches
c = os.environ.get("COMBINED", os.environ["LUSTRE"] + "/combined_cache")
names = [n for n in json.load(open(c + "/splits.json"))["train"] if n.startswith("MSL_")]
for kind in ("lesion", "rim", "healthy"):
    ds = InpaintPatches(c, names, size=96, samples_per_epoch=20, kind_p={kind: 1.0}, seed=0)
    s = collections.Counter()
    for i in range(20):
        b = ds[i]
        s["region_vox"] += int(b["region"].sum()); s["lesion_vox"] += int(b["lesion"].sum())
        assert b["image"].shape == (2, 96, 96, 96), b["image"].shape
    print(kind, dict(s), flush=True)
print("sampler OK on", len(names), "MSLesSeg scans")
PY
