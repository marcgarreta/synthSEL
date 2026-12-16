"""Segmentation by models trained on each ISBI-based set, as MSRepaint Fig. 13 (Zhang J. et al., 2025).

Reads the per-case metrics written by scripts/msrepaint/msr_evaluate.py,
<results>/<arm>_s<seed>/<test>/per_case.csv, averages each test case over the available seeds,
and draws one box per training set (ISBI, CarveMix, synthSEL with CarveMix masks, synthSEL with
lesion dictionaries) for every metric, one row per test set. Stars, as in MSRepaint: paired
Wilcoxon signed-rank test (per case, seeds averaged) between synthSEL with lesion dictionaries and
each other set, p < 0.05, not adjusted; a dagger marks synthSEL with CarveMix masks against
CarveMix itself (same masks, only the renderer differs). Voxel-wise F1 equals Dice for binary
masks, so it is not drawn twice. A summary table (mean over seeds of the per-case mean) is written
next to the figure.

    uv run --extra viz python -I scripts/figures/plot_msr_results.py --results results/msr \
        --out TFM_marcgarretabasora_M3/figures/msr_segmentation
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ARMS = [("isbi", "ISBI (real)"), ("carvemix", "CarveMix"),
        ("synth_carve", "synthSEL,\nCarveMix masks"), ("synth_dict", "synthSEL,\ndictionaries")]
COLORS = ["#9e9e9e", "#e6550d", "#3182bd", "#08519c"]
METRICS = [("dice", "Dice (= V-F1)"), ("voxel_ppv", "Precision"), ("voxel_tpr", "Sensitivity"),
           ("lesion_tpr", "L-TPR"), ("lesion_fpr", "L-FPR"), ("lesion_f1", "L-F1")]
TESTS = [("openms", "Open MS (= UMCL)"), ("mslesseg_test", "MSLesSeg test"),
         ("imaginem_test", "ImaginEM test")]


def read(results: Path, arm: str, test: str) -> dict[str, dict[str, float]]:
    """case -> metric -> mean over the seeds that have it."""
    per: dict[str, dict[str, list[float]]] = {}
    for run in sorted(results.glob(f"{arm}_s*")):
        f = run / test / "per_case.csv"
        if not f.exists():
            continue
        for r in csv.DictReader(open(f)):
            for k, _ in METRICS:
                v = float(r[k]) if r[k] not in ("", "nan") else np.nan
                per.setdefault(r["case"], {}).setdefault(k, []).append(v)
    return {c: {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                for k, v in m.items()} for c, m in per.items()}


def paired(a: dict, b: dict, k: str) -> float:
    common = [c for c in a if c in b and np.isfinite(a[c][k]) and np.isfinite(b[c][k])]
    d = np.array([a[c][k] - b[c][k] for c in common])
    if len(common) < 5 or not np.any(d):
        return float("nan")
    return float(wilcoxon(d).pvalue)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results/msr"))
    ap.add_argument("--out", type=Path, default=Path("TFM_marcgarretabasora_M3/figures/"
                                                     "msr_segmentation"))
    args = ap.parse_args()
    tests = [(t, n) for t, n in TESTS if any(args.results.glob(f"*_s*/{t}/per_case.csv"))]
    if not tests:
        raise SystemExit(f"no results under {args.results}")
    fig, axes = plt.subplots(len(tests), len(METRICS), figsize=(2.0 * len(METRICS),
                                                               2.4 * len(tests)), squeeze=False)
    rows = []
    for i, (test, tname) in enumerate(tests):
        data = {a: read(args.results, a, test) for a, _ in ARMS}
        for j, (k, kname) in enumerate(METRICS):
            ax = axes[i, j]
            vals = [[m[k] for m in data[a].values() if np.isfinite(m[k])] for a, _ in ARMS]
            pos = [x for x, v in enumerate(vals) if v]
            bp = ax.boxplot([vals[x] for x in pos], positions=pos, widths=0.6,
                            patch_artist=True, showfliers=False, medianprops={"color": "k"})
            for patch, x in zip(bp["boxes"], pos, strict=True):
                patch.set_facecolor(COLORS[x])
                patch.set_alpha(0.8)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.18 * (hi - lo))  # room for the marks inside the panel
            mark = ax.get_xaxis_transform()  # x in data, y in axes fraction
            for x, (a, _) in enumerate(ARMS[:3]):
                p = paired(data["synth_dict"], data[a], k) if data["synth_dict"] else np.nan
                if p < 0.05:
                    ax.text(x, 0.86, "*", color="#d7301f", ha="center", fontsize=12,
                            transform=mark)
            p = paired(data["synth_carve"], data["carvemix"], k)
            if p < 0.05:
                ax.text(1.5, 0.88, "†", color="#3182bd", ha="center", fontsize=10,
                        transform=mark)
            ax.set_xticks(range(len(ARMS)))
            ax.set_xticklabels([] if i < len(tests) - 1 else [n for _, n in ARMS],
                               rotation=90, fontsize=6.5)
            ax.tick_params(axis="y", labelsize=7)
            if i == 0:
                ax.set_title(kname, fontsize=9)
            if j == 0:
                ax.set_ylabel(tname, fontsize=9)
        for a, _ in ARMS:
            row = {"test": test, "arm": a, "n_cases": len(data[a]),
                   "seeds": len(list(args.results.glob(f"{a}_s*/{test}/per_case.csv")))}
            for k, _ in METRICS:
                v = [m[k] for m in data[a].values() if np.isfinite(m[k])]
                row[k] = round(float(np.mean(v)), 4) if v else ""
            rows.append(row)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}.pdf/.png/.csv")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
