"""3D coherence of repainted regions: is the texture as smooth along every axis as real tissue?

Reads the per-region axis steps written by evaluate_inpainting.py (coherence_metrics) and, per
kind of region, method and contrast, reports the median ratio repainted / real of the mean voxel
step along each axis, inside the region and across its border (1 = like real tissue; < 1 too
smooth; > 1 too rough or a seam). Axis 2 is the inferior-superior axis, along which axial slices
are stacked, so a model that painted axial slices independently would show an excess there:
the axial-excess index (ratio along axis 2 / mean ratio along axes 0 and 1) is 1 without such an
artefact, and is tested against 1 with a Wilcoxon signed-rank test on its logarithm.

    uv run python -I scripts/evaluation/analyse_coherence.py results/inpainting_final120k_coherence \
        --out results/coherence_final120k.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

CONTRASTS = {0: "FLAIR", 1: "T1"}


def ratios(rows: list[dict], where: str, c: int) -> np.ndarray:
    """(n regions, 3 axes) ratio prediction / real of the mean step `where` (in or bd)."""
    out = np.array([[float(r[f"{where}_{a}_c{c}"]) / max(float(r[f"real_{where}_{a}_c{c}"]),
                                                          1e-8) for a in range(3)]
                    for r in rows])
    return out[np.isfinite(out).all(1) & (out > 0).all(1)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path, help="folder with per_region.csv")
    ap.add_argument("--out", type=Path, default=None, help="optional CSV of the table")
    args = ap.parse_args()
    with open(args.run / "per_region.csv") as f:
        rows = list(csv.DictReader(f))
    if "in_0_c0" not in rows[0]:
        raise SystemExit("no coherence columns: rerun evaluate_inpainting.py with this version")
    table = []
    print(f"{'kind':8s} {'method':9s} {'contrast':8s} {'where':6s} "
          f"{'axis 0':>7s} {'axis 1':>7s} {'axis 2':>7s} {'axial excess':>13s} {'p':>8s}")
    for kind in dict.fromkeys(r["kind"] for r in rows):
        for method in dict.fromkeys(r["method"] for r in rows):
            rr = [r for r in rows if r["kind"] == kind and r["method"] == method]
            for c, name in CONTRASTS.items():
                for where, label in (("in", "inside"), ("bd", "border")):
                    q = ratios(rr, where, c)
                    excess = q[:, 2] / q[:, :2].mean(1)
                    lx = np.log(excess)
                    p = float(wilcoxon(lx).pvalue) if np.any(lx != 0) else 1.0
                    med = np.median(q, 0)
                    table.append({"kind": kind, "method": method, "contrast": name,
                                  "where": label, "n": len(q), "ratio_axis0": float(med[0]),
                                  "ratio_axis1": float(med[1]), "ratio_axis2": float(med[2]),
                                  "axial_excess": float(np.median(excess)), "wilcoxon_p": p})
                    print(f"{kind:8s} {method:9s} {name:8s} {label:6s} {med[0]:7.2f} {med[1]:7.2f} "
                          f"{med[2]:7.2f} {np.median(excess):13.2f} {p:8.2g}")
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
