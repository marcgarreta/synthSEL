"""Academic figure of the main pipeline, from the data saved by plot_pipeline.py.

Four stages, left to right, one image per stage (three for the follow-ups):
  A  real baseline (FLAIR) with its lesions
  B  mask evolution with known change: stable / growing (one ring per step) / new
  C  rendering: only the changed region R is repainted by the 3D diffusion model
  D  synthetic follow-ups t1-t3 and the per-lesion ground truth (changes.json)

    uv run --extra viz python -I scripts/figures/plot_pipeline_figure.py \
        --data figures/pipeline_overview.npz --out figures/pipeline_figure
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ORANGE = ["#fdd0a2", "#fd8d3c", "#d94801"]  # growth rings t1, t2, t3 (light to dark)
CORE, NEW, STABLE, RCOL = "#7f2704", "#2ca25f", "#9e9e9e", "#d7301f"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("figures/pipeline_overview.npz"))
    ap.add_argument("--out", type=Path, default=Path("figures/pipeline_figure"))
    args = ap.parse_args()
    d = dict(np.load(args.data, allow_pickle=True))
    images, labels, regions, blanked = d["images"], d["labels"], d["regions"], d["blanked"]
    target = int(d["target"])
    changes = json.loads(str(d["changes"]))
    new_ids = sorted({c["lesion"] for c in changes if c["kind"] == "new"})
    n = images.shape[0] - 1

    last = labels[-1]  # slice showing the growing and the new lesion together
    score = ((last == target).sum((0, 1)) > 0) * (np.isin(last, new_ids).sum((0, 1)) > 0)
    score = score * ((last == target) | np.isin(last, new_ids)).sum((0, 1))
    zs = int(score.argmax())
    view = slice(14, 82)

    def sl(vol):
        a = vol[view, view, zs]
        return np.rot90(a[::-1] if bool(d["flip_x"]) else a)

    lim = np.nanpercentile(images[0, 0][images[0, 0] != 0], [1, 99.5])

    def base(ax, img, alpha=1.0):
        ax.imshow(
            sl(img), cmap="gray", vmin=lim[0], vmax=lim[1], alpha=alpha, interpolation="nearest"
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6)

    def contour(ax, mask, color, ls="-", lw=1.2):
        m = sl(mask.astype(float))
        if m.max() > 0:
            ax.contour(m, levels=[0.5], colors=color, linewidths=lw, linestyles=ls)

    def fill(ax, mask, color, alpha=0.9):
        m = sl(mask)
        rgba = np.zeros((*m.shape, 4))
        rgba[m] = (*plt.matplotlib.colors.to_rgb(color), alpha)
        ax.imshow(rgba, interpolation="nearest")

    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans"})
    fw, fh = 7.2, 2.75
    fig = plt.figure(figsize=(fw, fh))
    gap, sgap = 0.03, 0.008  # gap between stages / between panels of one stage
    W = (1 - 2 * 0.005 - 3 * gap - 3 * sgap) / 7  # 7 square panels: A 1, B 1, C 2, D 3
    H = W * fw / fh
    y0 = 0.765 - H
    x = 0.005
    cols = {}
    for k, npan in (("A", 1), ("B", 1), ("C", 2), ("D", 3)):
        cols[k] = [x + i * (W + sgap) for i in range(npan)]
        x = cols[k][-1] + W + gap
    span = {k: (v[0], v[-1] + W - v[0]) for k, v in cols.items()}

    # ---------------- stage headers with arrows
    titles = {
        "A": "Real\nbaseline $t_0$",
        "B": "Mask evolution\n(known change)",
        "C": "Rendering of the changed voxels",
        "D": "Synthetic follow-ups + ground truth",
    }
    order = list(titles)
    for i, k in enumerate(order):
        x0, w = span[k]
        fig.patches.append(
            FancyBboxPatch(
                (x0, 0.845),
                w,
                0.145,
                boxstyle="round,pad=0.003,rounding_size=0.012",
                transform=fig.transFigure,
                facecolor="#eef3f8",
                edgecolor="#4a6a8a",
                linewidth=0.7,
            )
        )
        fig.text(x0 + w / 2, 0.978, rf"$\bf{{{k}}}$", ha="center", va="top", fontsize=8)
        fig.text(x0 + w / 2, 0.925, titles[k], ha="center", va="top", fontsize=6.4, linespacing=1.0)
        if i < len(order) - 1:
            nx = span[order[i + 1]][0]
            fig.patches.append(
                FancyArrowPatch(
                    (x0 + w + 0.002, 0.918),
                    (nx - 0.002, 0.918),
                    transform=fig.transFigure,
                    arrowstyle="-|>",
                    mutation_scale=8,
                    color="#4a6a8a",
                    linewidth=0.9,
                )
            )

    def note(k, text, y=None):
        x0, w = span[k]
        fig.text(
            x0 + w / 2, y0 - 0.03 if y is None else y, text, ha="center", va="top", fontsize=6.4
        )

    # ---------------- A: baseline with lesions
    ax = fig.add_axes([cols["A"][0], y0, W, H])
    base(ax, images[0, 0])
    contour(ax, labels[0] > 0, "#00bcd4", lw=0.9)
    ax.set_title("FLAIR", fontsize=6.6, pad=2)
    note("A", "ImaginEM test\npatient; cyan:\nreal lesions")

    # ---------------- B: evolved masks on the faded baseline
    ax = fig.add_axes([cols["B"][0], y0, W, H])
    base(ax, images[0, 0], alpha=0.3)
    stable = (labels[0] > 0) & (labels[0] != target)
    fill(ax, stable, "#616161", 1.0)
    for t in range(n, 0, -1):  # outer rings first
        fill(ax, labels[t] == target, ORANGE[t - 1], 1.0)
    fill(ax, labels[0] == target, CORE, 1.0)
    fill(ax, np.isin(labels[n], new_ids), NEW, 1.0)
    ax.set_title("masks $t_0$ to $t_3$", fontsize=6.6, pad=2)
    items = [
        ("#616161", "stable"),
        (CORE, "lesion at $t_0$"),
        (ORANGE[1], "growth ($t_1$-$t_3$)"),
        (NEW, "new lesion"),
    ]
    for j, (c, t) in enumerate(items):
        yy = y0 - 0.045 - j * 0.055
        fig.patches.append(
            FancyBboxPatch(
                (cols["B"][0] + 0.004, yy - 0.014),
                0.013,
                0.028,
                boxstyle="square,pad=0",
                transform=fig.transFigure,
                facecolor=c,
                edgecolor="none",
            )
        )
        fig.text(cols["B"][0] + 0.022, yy, t, va="center", fontsize=6.3)

    # ---------------- C: region R blanked -> repainted by the diffusion model
    ax = fig.add_axes([cols["C"][0], y0, W, H])
    base(ax, np.nan_to_num(blanked[0, 0], nan=0.0))
    fill(ax, regions[0], RCOL, 1.0)
    ax.set_title("input: $R$ blanked", fontsize=6.6, pad=2)
    ax = fig.add_axes([cols["C"][1], y0, W, H])
    base(ax, images[1, 0])
    contour(ax, regions[0], RCOL, lw=0.8)
    ax.set_title("output: $R$ repainted", fontsize=6.6, pad=2)
    note(
        "C",
        "the 3D diffusion model repaints only\nthe changed region $R$ (red); the rest\nis "
        "copied. Same masks for the heuristic\nand CarveMix renderers.",
    )

    # ---------------- D: follow-ups t1..t3 with ground-truth contours
    for t in range(1, n + 1):
        ax = fig.add_axes([cols["D"][t - 1], y0, W, H])
        base(ax, images[t, 0])
        contour(ax, labels[0] == target, "#00bcd4", ls="--", lw=0.8)
        contour(ax, labels[t] == target, ORANGE[2], lw=1.0)
        contour(ax, np.isin(labels[t], new_ids), NEW, lw=1.0)
        ax.set_title(f"$t_{t}$", fontsize=7, pad=2)
    grow = {
        c["step"]: c["volume_after_mm3"]
        for c in changes
        if c["lesion"] == target and c["kind"] == "grow"
    }
    v0 = next(c["volume_before_mm3"] for c in changes if c["lesion"] == target and c["step"] == 1)
    newv = {c["lesion"]: c["volume_after_mm3"] for c in changes if c["kind"] == "new"}
    rows = [["growing", f"{v0:.0f}"] + [f"{grow[t]:.0f}" for t in range(1, n + 1)]]
    for v in newv.values():
        rows.append(["new", "0"] + [f"{v:.0f}"] * n)
    x0, w = span["D"]
    note("D", "dashed: lesion at $t_0$; ground truth (mm$^3$):")
    tab = fig.add_axes([x0 + 0.02, 0.0, w - 0.04, y0 - 0.1])
    tab.axis("off")
    tb = tab.table(
        cellText=rows,
        colLabels=["lesion", "$t_0$"] + [f"$t_{t}$" for t in range(1, n + 1)],
        loc="upper center",
        cellLoc="center",
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(6.4)
    tb.scale(1, 1.25)
    for (r, _), cell in tb.get_celld().items():
        cell.set_linewidth(0.4)
        if r == 0:
            cell.set_facecolor("#eef3f8")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300)
    print("wrote", args.out.with_suffix(".pdf"), "| slice", zs, "| steps", n)


if __name__ == "__main__":
    main()
