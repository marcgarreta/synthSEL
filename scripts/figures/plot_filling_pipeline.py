"""Lesion filling with synthSEL, as a pipeline (Materials and methods, Lesion filling).

In the spirit of MSRepaint's Fig. 1(c-d) (Zhang J. et al., 2025): the image with lesions, the
region to repaint R (the lesion mask) and the empty lesion mask L go into the inpainting model,
which returns the filled image; the filled voxels are compared with the lesion-free reference.
Real outputs of `scripts/evaluation/evaluate_filling.py` on one ImaginEM test pair (follow-up with new
lesions; reference = baseline), chosen by a fixed rule: the case whose synthSEL (FLAIR + T1)
FLAIR RMSE is closest to the median of the 30 cases. FLAIR, axial slice with the most filled
voxels, zoomed on the filled region.

    uv run --extra viz python -I scripts/figures/plot_filling_pipeline.py \
        --results results/filling/imaginem --out figures/filling_pipeline
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FLAIR = 0


def median_case(folder: Path, method: str = "synthsel") -> str:
    rows = [r for r in csv.DictReader(open(folder / method / "per_case.csv"))
            if r["contrast"] == "flair"]
    med = float(np.median([float(r["rmse"]) for r in rows]))
    return min(rows, key=lambda r: abs(float(r["rmse"]) - med))["case"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results/filling/imaginem"))
    ap.add_argument("--case", default=None)
    ap.add_argument("--half", type=int, default=32, help="half side of the zoom window (voxels)")
    ap.add_argument("--out", type=Path, default=Path("figures/filling_pipeline"))
    args = ap.parse_args()

    case = args.case or median_case(args.results)
    inp = dict(np.load(args.results / "inputs" / "slices.npz"))[case].astype(np.float32)
    img, ref, fill, brain = inp[FLAIR], inp[2 + FLAIR], inp[4] > 0, inp[5] > 0
    out = dict(np.load(args.results / "synthsel" / "slices.npz"))[case].astype(np.float32)[FLAIR]
    lo, hi = np.percentile(ref[brain], [0.5, 99.5])

    # zoom window centred on the filled voxels
    cx, cy = np.round(np.argwhere(fill).mean(0)).astype(int)
    h = args.half
    x0, y0 = max(cx - h, 0), max(cy - h, 0)
    win = (slice(x0, x0 + 2 * h), slice(y0, y0 + 2 * h))

    def crop(a):
        return a[win].T

    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig_w, fig_h = 6.3, 1.45
    fig = plt.figure(figsize=(fig_w, fig_h))
    pw = 0.14  # panel width (figure fraction); square panels
    ph = pw * fig_w / fig_h
    yb = 0.17
    xs = [0.01, 0.16, 0.31, 0.635, 0.845]  # input, R, L, filled, reference

    def panel(x, a, title, cmap="gray", vmin=lo, vmax=hi):
        ax = fig.add_axes([x, yb, pw, ph])
        ax.imshow(crop(a), cmap=cmap, vmin=vmin, vmax=vmax, origin="lower",
                  interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
            s.set_color("0.5")
        fig.text(x + pw / 2, yb - 0.04, title, ha="center", va="top", fontsize=7)
        return ax

    panel(xs[0], img, "Input $y$")
    panel(xs[1], fill.astype(float), "Region $R$", vmin=0, vmax=1)
    panel(xs[2], np.zeros_like(img), r"Lesion mask $L=\emptyset$", vmin=0, vmax=1)
    a_out = panel(xs[3], out, r"Filled $\hat x_0$")
    a_ref = panel(xs[4], ref, "Reference")
    for ax in (a_out, a_ref):  # the voxels that are compared
        ax.contour(crop(fill.astype(float)), levels=[0.5], colors="#d62728", linewidths=0.6,
                   origin="lower")

    # model box between the inputs and the output
    bx0, bx1 = xs[2] + pw + 0.022, xs[3] - 0.022
    by = yb + ph / 2
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((bx0 + 0.012, by - 0.17), bx1 - bx0 - 0.024, 0.34,
                                boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc="#e6e6e6", ec="0.35", lw=0.8))
    ax.text((bx0 + bx1) / 2, by, "synthSEL\n(3D diffusion\ninpainting)", ha="center",
            va="center", fontsize=6.6, linespacing=1.15)
    for p, q in (((bx0 - 0.016, by), (bx0 + 0.010, by)), ((bx1 - 0.010, by), (bx1 + 0.016, by))):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color="0.25",
                                     lw=0.9))
    # comparison between filled and reference
    xm = (xs[3] + pw + xs[4]) / 2
    ax.text(xm, by, "vs", ha="center", va="center", fontsize=7.5, color="0.3")
    ax.text(xm, yb + ph + 0.035, "compared inside $R$", ha="center", va="bottom", fontsize=6.5,
            color="0.3")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300)
    print("saved", args.out, "case", case)


if __name__ == "__main__":
    main()
