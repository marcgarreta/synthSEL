"""Which time point do the ImaginEM lesion masks fit: baseline, follow-up, or both?

Each pair has one label map (`seg`: 1 = pre-existing lesion, 2 = new lesion) on the common grid
of its two scans; the provider does not say on which scan it was drawn. For every pair and time
point, FLAIR is z-scored inside the brain and, per label:

    contrast    median FLAIR inside the mask minus median in a 2-voxel ring around it
    auc         how well FLAIR separates mask voxels from ring voxels (1 = perfect border)
    edge        median FLAIR of the mask's outermost voxel layer minus the ring median; if the
                masks were drawn on the follow-up and lesions grew, this edge is dimmer at
                baseline than at follow-up

Label 2 is a sanity check (absent at baseline, so low contrast at t0, high at t1). Reported as
medians over pairs, with a Wilcoxon signed-rank test of t1 vs t0 for label 1.

    uv run python -I scripts/data/check_label_timepoint.py --n 30 --out docs/T2/label_timepoint.csv
"""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure
from scipy.stats import wilcoxon

STRUCT = generate_binary_structure(3, 1)


def load(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(path).dataobj).astype(np.float32)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a mask voxel is brighter than a ring voxel (Mann-Whitney)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(flair: np.ndarray, brain: np.ndarray, mask: np.ndarray, other: np.ndarray
        ) -> dict[str, float]:
    ring = binary_dilation(mask, STRUCT, iterations=2) & ~mask & brain & ~other
    edge = mask & ~binary_erosion(mask, STRUCT)
    r = np.median(flair[ring])
    return {"contrast": float(np.median(flair[mask]) - r),
            "auc": auc(flair[mask], flair[ring]),
            "edge": float(np.median(flair[edge]) - r)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=Path("data/raw/imaginem_longitudinal"))
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=30, help="pairs (evenly spread over the split)")
    ap.add_argument("--out", type=Path, default=None, help="optional per-pair CSV")
    args = ap.parse_args()
    pairs = json.loads((args.cache / "splits.json").read_text())[args.split]
    pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, min(args.n, len(pairs))).astype(int)]
    rows = []
    for pair in pairs:
        folder = args.raw / pair
        seg = load(folder / f"{pair}_seg.nii.gz").astype(np.int32)
        row = {"pair": pair}
        for t, name in (("t0", "baseline"), ("t1", "followup")):
            flair = load(folder / f"{pair}_flair_{name}.nii.gz")
            brain = flair != 0
            v = flair[brain]
            flair = (flair - v.mean()) / (v.std() + 1e-6)
            for lab in (1, 2):
                mask = (seg == lab) & brain
                if mask.sum() < 10:
                    continue
                for k, x in fit(flair, brain, mask, (seg > 0) & ~mask).items():
                    row[f"l{lab}_{k}_{t}"] = x
        rows.append(row)
        print(pair, " ".join(f"{k}={v:.2f}" for k, v in row.items() if k != "pair"), flush=True)
    print(f"\n{len(rows)} pairs of the {args.split} split; medians over pairs")
    print(f"{'label':6s} {'measure':9s} {'baseline':>9s} {'follow-up':>10s} {'p (t1 vs t0)':>13s}")
    for lab, name in ((1, "1 pre"), (2, "2 new")):
        for k in ("contrast", "auc", "edge"):
            a = np.array([r.get(f"l{lab}_{k}_t0", np.nan) for r in rows])
            b = np.array([r.get(f"l{lab}_{k}_t1", np.nan) for r in rows])
            ok = np.isfinite(a) & np.isfinite(b)
            p = float(wilcoxon(b[ok], a[ok]).pvalue) if ok.sum() > 5 else float("nan")
            print(f"{name:6s} {k:9s} {np.median(a[ok]):9.2f} {np.median(b[ok]):10.2f} {p:13.2g}")
    if args.out:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "pair", k))
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
