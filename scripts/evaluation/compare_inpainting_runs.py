"""Compare two inpainting-accuracy runs of the diffusion model on the same regions.

evaluate_inpainting.py draws the regions with fixed seeds, so two runs with the same checkpoint
and --n repaint the same regions in the same order (checked through the region size). The
diffusion rows are paired region by region: median of each metric per run, median paired
difference (B - A) and Wilcoxon signed-rank p-value, per kind of region and contrast.

    uv run python -I scripts/evaluation/compare_inpainting_runs.py results/inpainting_final120k \
        results/inpainting_final120k_resample2 --out results/resample_ablation.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

METRICS = ("mae_c0", "psnr_c0", "ssim_c0", "mae_c1", "psnr_c1", "ssim_c1")


def load(run: Path) -> list[dict]:
    with open(run / "per_region.csv") as f:
        return [r for r in csv.DictReader(f) if r["method"] == "diffusion"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path, help="reference run (e.g. plain sampling)")
    ap.add_argument("b", type=Path, help="compared run (e.g. with resampling)")
    ap.add_argument("--out", type=Path, default=None, help="optional CSV of the table")
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    if len(a) != len(b) or any(
        x["kind"] != y["kind"] or x["voxels"] != y["voxels"] for x, y in zip(a, b, strict=True)
    ):
        raise SystemExit("the two runs do not contain the same regions in the same order")
    rows = []
    for kind in dict.fromkeys(r["kind"] for r in a):
        ia = [r for r in a if r["kind"] == kind]
        ib = [r for r in b if r["kind"] == kind]
        for m in METRICS:
            va = np.array([float(r[m]) for r in ia])
            vb = np.array([float(r[m]) for r in ib])
            ok = np.isfinite(va) & np.isfinite(vb)
            d = vb[ok] - va[ok]
            p = float(wilcoxon(vb[ok], va[ok]).pvalue) if np.any(d != 0) else 1.0
            better = (d < 0) if m.startswith("mae") else (d > 0)
            rows.append(
                {
                    "kind": kind,
                    "metric": m,
                    "n": int(ok.sum()),
                    "median_a": float(np.median(va[ok])),
                    "median_b": float(np.median(vb[ok])),
                    "median_diff_b_minus_a": float(np.median(d)),
                    "share_b_better": float(np.mean(better)),
                    "wilcoxon_p": p,
                }
            )
    print(f"A = {args.a}\nB = {args.b}")
    print(f"{'kind':8s} {'metric':8s} {'A':>8s} {'B':>8s} {'B-A':>8s} {'B better':>9s} {'p':>9s}")
    for r in rows:
        print(
            f"{r['kind']:8s} {r['metric']:8s} {r['median_a']:8.3f} {r['median_b']:8.3f} "
            f"{r['median_diff_b_minus_a']:+8.3f} {r['share_b_better']:9.2f} {r['wilcoxon_p']:9.2g}"
        )
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
