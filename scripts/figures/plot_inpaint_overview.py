"""Overview of the inpainting model: training regions, the reverse loop and the two tasks.

One figure in the structure of MSRepaint's Fig. 1 (Zhang J. et al., 2025), replacing separate
filling and synthesis figures:

(a) Training: the three kinds of training region drawn by `synthsel.diffusion.patches`
    (healthy, lesion, rim), each on a real ImaginEM training patch with R (red) and L (green).
(b) Inference: one reverse step, x_t -> U-Net -> DDIM step -> known image outside R
    (Eq. repaint) -> x_{t-1}, repeated 100 times (frames of the filling run).
(c) Tasks, input -> output, zoomed on the region: filling (follow-up with a new lesion, R =
    lesion, L empty) and synthesis (baseline of the same pair, L = that lesion's shape, R = L
    plus a 2-voxel margin).

Panels (b) and (c) reuse the arrays saved by `scripts/figures/plot_filling_scheme.py` (the trained
model run on ImaginEM test pair TTO_04_05): figures/filling_scheme.npz and
figures/synthesis_scheme.npz. The healthy and lesion training examples come from the same files;
the rim example is drawn here from the cache (no model needed).

    uv run --extra dl --extra viz python -I scripts/figures/plot_inpaint_overview.py \
        --out figures/inpaint_overview
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RCOL, LCOL = "#d62728", "#1b9e77"


def rim_example(cache: Path, seed: int) -> dict:
    """First readable `rim` training region of the first training pair (cerebral slice)."""
    import torch

    import synthsel.diffusion.patches as P
    from synthsel.data.imaginem import load_cached

    train = json.loads((cache / "splits.json").read_text())["train"][0]
    centres, orig = [], P.crop

    def spy(array, centre, size_, fill=0.0):
        centres.append(np.asarray(centre).copy())
        return orig(array, centre, size_, fill)

    P.crop = spy
    area = (np.asarray(load_cached(cache, train).image[0]) != 0).sum((0, 1))
    try:
        for s in range(seed, seed + 400):
            ds = P.InpaintPatches(str(cache), [train], size=96, kind_p={"rim": 1.0}, seed=s)
            centres.clear()
            torch.manual_seed(s)
            b = ds[0]
            les = b["lesion"][0].numpy() > 0
            zl = int(np.argmax(les.sum((0, 1))))
            zz = int(centres[0][2] - 48 + zl)
            if (300 <= int(b["region"].sum()) <= 1500 and int(les.sum()) >= 150
                    and 0 <= zz < len(area) and area[zz] >= 0.85 * area.max()):
                break
    finally:
        P.crop = orig
    return {"x0": b["image"][0].numpy()[:, :, zl], "R": (b["region"][0].numpy() > 0)[:, :, zl],
            "L": les[:, :, zl]}


def zoom_box(mask: np.ndarray, half: int) -> tuple[slice, slice]:
    cx, cy = np.round(np.argwhere(mask).mean(0)).astype(int)
    x0 = int(np.clip(cx - half, 0, mask.shape[0] - 2 * half))
    y0 = int(np.clip(cy - half, 0, mask.shape[1] - 2 * half))
    return slice(x0, x0 + 2 * half), slice(y0, y0 + 2 * half)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--filling", type=Path, default=Path("figures/filling_scheme.npz"))
    ap.add_argument("--synthesis", type=Path, default=Path("figures/synthesis_scheme.npz"))
    ap.add_argument("--growth", type=Path, default=Path("figures/growth_scheme.npz"))
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--half", type=int, default=20, help="half side of the task zoom (voxels)")
    ap.add_argument("--out", type=Path, default=Path("figures/inpaint_overview"))
    args = ap.parse_args()
    fil = dict(np.load(args.filling, allow_pickle=False))
    syn = dict(np.load(args.synthesis, allow_pickle=False))
    gro = dict(np.load(args.growth, allow_pickle=False)) if args.growth.exists() else None
    rim_npz = args.out.with_name(args.out.name + "_rim.npz")
    if rim_npz.exists():
        rim = dict(np.load(rim_npz))
    else:
        rim = rim_example(args.cache, args.seed)
        np.savez_compressed(rim_npz, **rim)
    lim = np.percentile(fil["flair_brain"], [1, 99.7])
    lim[0] = -1.0  # a narrower window keeps tissue contrast visible (the FLAIR is capped at 1.29)
    hea_npz = args.out.with_name(args.out.name + "_healthy.npz")
    hea = dict(np.load(hea_npz)) if hea_npz.exists() else None

    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig_w, fig_h = 6.3, 5.2
    fig = plt.figure(figsize=(fig_w, fig_h))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.set_axis_off()
    asp = fig_w / fig_h
    GREY = "0.35"

    def frame(x0, y0, x1, y1, title):
        bg.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                    boxstyle="round,pad=0.003,rounding_size=0.012",
                                    fc="none", ec="0.78", lw=0.6))
        bg.text(x0 + 0.012, y1 - 0.014, title, ha="left", va="top", fontsize=7.5,
                fontweight="bold")

    def img(x, y, w, a, label=None, R=None, L=None, binary=False, box=None, top=None,
            point=None, win=None):
        h = w * asp
        ax = fig.add_axes([x, y, w, h])
        a = np.asarray(a, float)
        if box is not None:
            a = a[box]
            R = None if R is None else np.asarray(R)[box]
            L = None if L is None else np.asarray(L)[box]
        if binary:
            ax.imshow(a.T, cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest")
        else:
            wv = lim if win is None else win
            ax.imshow(a.T, cmap="gray", vmin=wv[0], vmax=wv[1], origin="lower",
                      interpolation="nearest")
        for m, col in ((R, RCOL), (L, LCOL)):
            if m is not None and np.asarray(m).any():
                ax.contour(np.asarray(m).T.astype(float), levels=[0.5], colors=col,
                           linewidths=0.7, origin="lower")
        if point is not None and np.asarray(point).any():
            pm = np.asarray(point)
            cx, cy = np.argwhere(pm).mean(0)
            n_ = pm.shape[0]
            dx = 18 if cx < n_ / 2 else -18
            dy = 18 if cy < n_ / 2 else -18
            ax.annotate("", xy=(cx, cy), xytext=(cx + dx, cy + dy),
                        arrowprops=dict(arrowstyle="-|>", color=RCOL, lw=0.9, shrinkA=0,
                                        shrinkB=3, mutation_scale=7))
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_linewidth(0.4)
            s_.set_color("0.6")
        if label:
            bg.text(x + w / 2, y - 0.010, label, ha="center", va="top", fontsize=6.3)
        if top:
            bg.text(x + w / 2, y + h + 0.008, top, ha="center", va="bottom", fontsize=6.3)
        return h

    def line(pts, arrow_end=False, color=GREY, lw=0.8):
        """Orthogonal connector through `pts` (list of (x, y)), with an arrow head at the end."""
        xs, ys = zip(*pts, strict=True)
        if not arrow_end:
            bg.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt")
            return
        bg.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle="butt")
        bg.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7,
                                     color=color, lw=lw, shrinkA=0, shrinkB=0))

    def unet_icon(x, y, w, h):
        """Small U-shaped sketch of the encoder-decoder: blocks go down, then up, with skips."""
        n = 4
        bw = w / (2 * n + 0.6)
        gap = bw * 0.6 / (2 * n - 1)
        bh = h / (n + 0.4)
        step = bh * 0.8
        centres = []
        for k in range(2 * n):
            kk = k if k < n else 2 * n - 1 - k
            bx = x + k * (bw + gap)
            by = y + h - bh - kk * step
            fc = "#a6cee3" if k < n else "#fdbf6f"
            if k in (n - 1, n):
                fc = "#cfcfcf"
            bg.add_patch(FancyBboxPatch((bx, by), bw, bh * 0.85, boxstyle="square,pad=0",
                                        fc=fc, ec="0.45", lw=0.4))
            centres.append((bx, by + bh * 0.425, bw))
        for k in range(n - 1):
            xl, yl, wl = centres[k]
            xr, yr, wr = centres[2 * n - 1 - k]
            bg.plot([xl + wl, xr], [yl, yr], color="0.6", lw=0.5, ls=(0, (2, 2)))

    # ------------------------------------------------------------------ (a) training
    frame(0.008, 0.50, 0.992, 0.99, "(a) Training")
    w = 0.085
    h = w * asp
    for t, x in (("noisy patch", 0.13), ("$R$", 0.225), ("$L$", 0.32)):
        bg.text(x + w / 2, 0.915, t, ha="center", va="bottom", fontsize=6.3)
    h_x0, h_R = (hea["x0"], hea["R"]) if hea is not None else (fil["tr_x0"], fil["tr_R"])
    kinds = [("Healthy", 0.25, "paints healthy tissue", h_x0, h_R, np.zeros_like(h_R)),
             ("Lesion", 0.40, "paints a whole lesion", syn["tr_x0"], syn["tr_R"], syn["tr_L"]),
             ("Shell", 0.35, "paints a growth shell", rim["x0"], rim["R"], rim["L"])]
    # the network gets a noisy version of the real patch (cosine schedule, t = 500 of 1000)
    abar = np.cos((0.5 + 0.008) / 1.008 * np.pi / 2) ** 2 / np.cos(0.008 / 1.008 * np.pi / 2) ** 2
    a_t, b_t = float(np.sqrt(abar)), float(np.sqrt(1 - abar))
    rng_n = np.random.default_rng(1)
    ys = [0.785, 0.645, 0.505]
    yc = [y + h / 2 for y in ys]
    bus1, bus2 = 0.60, 0.80
    ux, uw, uh = 0.64, 0.13, 0.15
    ymid = yc[1]
    for (name, p_, learns, x0, R, L), y, c in zip(kinds, ys, yc, strict=True):
        img(0.13, y, w, a_t * x0 + b_t * rng_n.standard_normal(x0.shape), point=R, win=(-3, 3))
        img(0.225, y, w, R.astype(float), binary=True)
        img(0.32, y, w, L.astype(float), binary=True)
        bg.text(0.02, c + 0.012, name, ha="left", va="center", fontsize=7, fontweight="bold")
        bg.text(0.02, c - 0.014, f"$p={p_:.2f}$", ha="left", va="center", fontsize=6.0,
                color="0.4")
        bg.text(0.43, c, learns, ha="left", va="center", fontsize=6.3, color="0.25")
        line([(0.585, c), (bus1, c)])
        # output image: the real patch the network recovers
        img(0.835, y, w, x0, point=R)
        line([(bus2, c), (0.835 - 0.006, c)], arrow_end=True)
    line([(bus1, yc[0]), (bus1, yc[2])])
    line([(bus1, ymid), (ux - 0.008, ymid)], arrow_end=True)
    unet_icon(ux, ymid - uh / 2, uw, uh)
    line([(ux + uw + 0.008, ymid), (bus2, ymid)])
    line([(bus2, yc[0]), (bus2, yc[2])])

    # ------------------------------------------------------------------ (b) inference
    frame(0.008, 0.01, 0.49, 0.475, "(b) Inference")
    wb = 0.105
    yb = 0.215
    noise = np.random.default_rng(0).standard_normal(fil["inf_out"].shape) * 1.1 - 0.3
    hb = img(0.035, yb, wb, fil["inf_xt"], "$x_t$", R=fil["inf_R"], win=(-3, 3))
    img(0.375, yb, wb, fil["inf_out"], "$x_0$", R=fil["inf_R"])
    ib, iw, ih = 0.19, 0.125, 0.09
    ycn = yb + hb / 2
    unet_icon(ib, ycn - ih / 2, iw, ih)
    line([(0.035 + wb + 0.008, ycn), (ib - 0.008, ycn)], arrow_end=True)
    line([(ib + iw + 0.008, ycn), (0.375 - 0.006, ycn)], arrow_end=True)
    # loop over the network: the repainted image goes back in for the next iteration
    ytop = ycn + ih / 2 + 0.055
    line([(ib + iw - 0.01, ycn + ih / 2 + 0.008), (ib + iw - 0.01, ytop), (ib + 0.01, ytop),
          (ib + 0.01, ycn + ih / 2 + 0.008)], arrow_end=True)
    bg.text(ib + iw / 2, ytop + 0.008, "Next repaint iteration", ha="center", va="bottom",
            fontsize=6.3, color="0.25")
    bg.text(0.249, 0.075,
            r"$x_{t-1}\leftarrow R\odot x_{t-1}+(1-R)\odot y_{t-1}$", ha="center",
            va="center", fontsize=7.0, color="0.15")

    # ------------------------------------------------------------------ (c) tasks
    frame(0.50, 0.01, 0.992, 0.475, "(c) Tasks")
    wc = 0.062
    cols = [0.625, 0.705, 0.785, 0.895]
    rows = [(0.295, "Filling", fil, False), (0.195, "New lesion", syn, True),
            (0.095, "Growth", gro, True)]
    for i, (y, name, d, has_l) in enumerate(rows):
        if d is None:
            continue
        bx = zoom_box(d["inf_R"], args.half)
        top = i == 0
        img(cols[0], y, wc, d["inf_y"], None, box=bx, top="input" if top else None)
        img(cols[1], y, wc, d["inf_R"].astype(float), None, binary=True, box=bx,
            top="$R$" if top else None)
        L = d["inf_L"].astype(float) if (has_l and "inf_L" in d) else np.zeros_like(
            d["inf_R"], float)
        img(cols[2], y, wc, L, None, binary=True, box=bx, top="$L$" if top else None)
        hc = img(cols[3], y, wc, d["inf_out"], None, box=bx, top="output" if top else None)
        line([(cols[2] + wc + 0.008, y + hc / 2), (cols[3] - 0.008, y + hc / 2)],
             arrow_end=True)
        bg.text(0.515, y + hc / 2, name, ha="left", va="center", fontsize=6.8,
                fontweight="bold")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300)
    print("saved", args.out)


if __name__ == "__main__":
    main()
