"""Cache ImaginEM pairs for training (z-scored, brain-cropped, float16) and write the splits.

    uv run python -I scripts/data/prepare_imaginem.py --root data/raw/imaginem_longitudinal \
        --cache data/interim/imaginem_cache --workers 16
    # resampled to 1 mm isotropic (the grid of MSLesSeg and ISBI 2015)
    uv run python -I scripts/data/prepare_imaginem.py --voxel 1.0 --cache data/interim/imaginem_cache_1mm

Writes <cache>/<pair>/{image.npy, seg.npy, meta.json} and <cache>/splits.json, a patient-level
train/val/test split (70/10/20, stratified by cohort). Pairs already cached are skipped.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from synthsel.data.imaginem import cache_pair, list_pairs, patient_of, split_by_patient


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("data/raw/imaginem_longitudinal"))
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voxel", type=float, default=None,
                    help="resample to isotropic voxels of this size in mm (e.g. 1.0); "
                         "default: keep the native grid (0.86 or 0.94 mm)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs (testing)")
    args = ap.parse_args()

    pairs = list_pairs(args.root)
    if args.limit:
        pairs = pairs[: args.limit]
    todo = [p for p in pairs if not (args.cache / p / "meta.json").exists()]
    print(f"{len(pairs)} pairs, {len(todo)} to cache")
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(cache_pair, args.root, p, args.cache, args.voxel): p for p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)

    splits = split_by_patient(pairs, seed=args.seed)
    for name, ps in splits.items():
        print(f"{name}: {len(ps)} pairs, {len({patient_of(p) for p in ps})} patients")
    (args.cache / "splits.json").write_text(json.dumps(splits, indent=1))


if __name__ == "__main__":
    main()
