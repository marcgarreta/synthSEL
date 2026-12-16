"""Segmentation with each ISBI-based training set, in the layout of MSRepaint Fig. 13.

One panel per test set, the metrics along the x-axis and one box per training set (ISBI, CarveMix,
synthSEL with the CarveMix masks, synthSEL with lesion dictionaries); each box is the test cases,
with the three seeds averaged per case (scripts/figures/plot_msr_results.py:read). No significance marks;
the panel titles give the number of test cases. V-F1 equals Dice for binary masks and is not drawn.

    uv run --extra viz python -I scripts/figures/plot_msr_fig13.py --results results/msr \
        --tests openms mslesseg_test --out TFM_marcgarretabasora_M3/figures/msr_fig13
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_msr_results import read  # noqa: E402

ARMS = [("isbi", "ISBI (real)"), ("carvemix", "CarveMix on ISBI"),
        ("synth_carve", "synthSEL on ISBI with CarveMix masks"),
        ("synth_dict", "synthSEL with lesion dictionaries")]
COLORS = ["#8fb8de", "#f5b27a", "#cdb4db", "#a8d08d"]
METRICS = [("dice", "Dice"), ("lesion_fpr", "L-FPR"), ("lesion_tpr", "L-TPR"),
           ("voxel_ppv", "Precision"), ("voxel_tpr", "Sensitivity"), ("lesion_f1", "L-F1")]
LOWER_IS_BETTER = {"lesion_fpr"}
TESTS = {"openms": "Open MS (= UMCL)", "mslesseg_test": "MSLesSeg test",
         "imaginem_test": "ImaginEM test"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results/msr"))
    ap.add_argument("--tests", nargs="+", default=["openms", "mslesseg_test"])
    ap.add_argument("--out", type=Path, default=Path("figures/msr_fig13"))
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    n = len(args.tests)
    fig, axes = plt.subplots(n, 1, figsize=(6.3, 2.35 * n + 0.45), squeeze=False)
    w = 0.18
    for i, test in enumerate(args.tests):
        ax = axes[i, 0]
        data = {a: read(args.results, a, test) for a, _ in ARMS}
        for j, (k, _) in enumerate(METRICS):
            for a_i, (a, _) in enumerate(ARMS):
                v = np.array([m[k] for m in data[a].values()])
                v = v[np.isfinite(v)]
                x = j + (a_i - 1.5) * w
                ax.boxplot(v, positions=[x], widths=w * 0.85, patch_artist=True,
                           showfliers=True, medianprops={"color": "0.15", "lw": 0.8},
                           boxprops={"facecolor": COLORS[a_i], "edgecolor": "0.3", "lw": 0.6},
                           whiskerprops={"color": "0.3", "lw": 0.6},
                           capprops={"color": "0.3", "lw": 0.6},
                           flierprops={"marker": "o", "ms": 2.2, "mfc": "none",
                                       "mec": "0.4", "mew": 0.5})
        for j, (k, _) in enumerate(METRICS):
            if k in LOWER_IS_BETTER:
                ax.axvspan(j - 0.5, j + 0.5, color="0.94", zorder=0)
        ax.set_xticks(range(len(METRICS)))
        better = {k: "↓ lower is better" if k in LOWER_IS_BETTER else "↑ higher is better"
                  for k, _ in METRICS}
        ax.set_xticklabels([f"{t}\n{better[k]}" for k, t in METRICS], fontsize=7)
        for lab, (k, _) in zip(ax.get_xticklabels(), METRICS, strict=True):
            lab.set_color("#b35806" if k in LOWER_IS_BETTER else "0.1")
        ax.set_xlim(-0.5, len(METRICS) - 0.5)
        ax.set_ylim(0, 1.03)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel("Score")
        ax.grid(axis="y", ls="--", color="0.85", lw=0.5)
        ax.set_axisbelow(True)
        n_cases = len(data[ARMS[0][0]])
        tag = f"({chr(97 + i)}) " if n > 1 else ""
        ax.set_title(f"{tag}{TESTS[test]}, n = {n_cases} test cases", fontsize=7.5, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="0.3", lw=0.6) for c in COLORS]
    fig.legend(handles, [t for _, t in ARMS], loc="lower center", ncol=2, frameon=False,
               fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07 if n > 1 else 0.13, 1, 1), h_pad=0.8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=220)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
