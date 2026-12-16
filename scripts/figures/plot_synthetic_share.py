"""New-lesion F1 against the share of synthetic pairs in the training set.

The three proportions that the arms of the new-lesion test cover: no synthetic pairs (`real25`),
241 synthetic pairs added to the 54 real pairs of 25 % of the patients (82 % synthetic), and only
synthetic pairs (100 %). One line per renderer, mean over the three seeds (synthetic-only arms
have one seed), with the model trained on all the real pairs as a dashed line. Layout after the
real to synthetic ratios of Mathur et al. (2025), Table 1 / Fig. 2.

    uv run --extra viz python -I scripts/figures/plot_synthetic_share.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "newlesion"
OUT = ROOT / "TFM_marcgarretabasora_M3" / "figures"
REN = [("heuristic", "rule-based", "#e08a1e"), ("carvemix", "CarveMix", "#8c8c8c"),
       ("diffusion", "diffusion", "#1f5fa8")]
TESTS = [("real_test", "ImaginEM test"), ("msseg2", "MSSEG-2")]


def f1(arm: str, test: str) -> float:
    return json.loads((RES / arm / test / "summary.json").read_text())["pooled_f1"]


def seeds(base: str, test: str) -> list[float]:
    return [f1(a, test) for a in (base, f"{base}_s1", f"{base}_s2")]


def main() -> None:
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    share = [0.0, 241 / 295, 1.0]
    for ax, (test, title) in zip(axes, TESTS, strict=True):
        base = seeds("real25", test)
        for ren, name, col in REN:
            mixed = seeds(f"real25_{ren}", test)
            ys = [np.mean(base), np.mean(mixed), f1(ren, test)]
            err = [np.std(base, ddof=1), np.std(mixed, ddof=1), 0.0]
            ax.errorbar(100 * np.array(share), ys, yerr=err, marker="o", ms=3.5, lw=1.0,
                        color=col, capsize=2, label=name)
        ax.axhline(np.mean(seeds("real", test)), color="0.3", lw=0.8, ls="--",
                   label="all real pairs")
        ax.set_title(title, fontsize=7.5, fontweight="bold", loc="left")
        ax.set_xlabel("synthetic pairs in the training set (%)", fontsize=6.5)
        ax.set_xticks([0, 82, 100])
        ax.tick_params(labelsize=6)
        ax.grid(color="0.92", lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("lesion-wise F1", fontsize=6.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "synthetic_share.pdf")
    fig.savefig(ROOT / "figures" / "synthetic_share.png", dpi=200)
    print("wrote", OUT / "synthetic_share.pdf")


if __name__ == "__main__":
    main()
