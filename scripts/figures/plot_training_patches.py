"""Figure of how training patches are built from a cached volume (Materials and methods).

For one ImaginEM training pair, the three kinds of training region of `InpaintPatches` (the same
code that trains the model) are drawn once each. Columns: the whole axial slice at 1 mm with the
96^3 patch outlined; the real FLAIR patch (the target); the region R to repaint; the lesion mask
L inside R; and the network input (the patch with R blanked). For each kind, the first draw
(seeds 3, 4, ...) with 300-1500 region voxels and, for lesion and rim, at least 150 lesion voxels
in R, on a cerebral slice (brain area at least 75 % of the largest), is shown, so that R and L
are visible; not hand-picked. The slice is where L (R for healthy) is largest.

    uv run --extra dl --extra viz python -I scripts/figures/plot_training_patches.py \
        --cache data/interim/imaginem_cache --out figures/training_patches
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

import synthsel.diffusion.patches as P

RCOL, LCOL = "#e41a1c", "#00b894"
KINDS = [("lesion", "Lesion (p = 0.40)"), ("rim", "Shell (p = 0.35)"), ("healthy", "Healthy (p = 0.25)")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--pair", default=None, help="training pair (default: first of the split)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("figures/training_patches"))
    args = ap.parse_args()
    name = args.pair or json.loads((args.cache / "splits.json").read_text())["train"][0]

    centres = []
    orig = P.crop

    def spy(array, centre, size, fill=0.0):
        centres.append(np.asarray(centre).copy())
        return orig(array, centre, size, fill)

    P.crop = spy
    _p = P.load_cached(args.cache, name)
    area = (np.asarray(_p.image[0]) != 0).sum((0, 1))  # brain voxels per axial slice

    def slice_of(b, pc, kind):
        m = (b["lesion"] if kind != "healthy" else b["region"])[0].numpy() > 0
        zl = int(np.argmax(m.sum((0, 1))))
        return zl, int(pc[2] - 48 + zl)

    rows = []
    for kind, _ in KINDS:
        for seed in range(args.seed, args.seed + 200):  # first draw that is easy to read
            ds = P.InpaintPatches(str(args.cache), [name], size=96, kind_p={kind: 1.0}, seed=seed)
            centres.clear()
            torch.manual_seed(seed)
            b = ds[0]
            r_n = int(b["region"].sum())
            l_n = int(b["lesion"].sum())
            zl, zz = slice_of(b, centres[0], kind)
            cerebral = 0 <= zz < len(area) and area[zz] >= 0.75 * area.max()
            if cerebral and 300 <= r_n <= 1500 and (kind == "healthy" or l_n >= 150):
                break
        rows.append((kind, b, centres[0]))
    P.crop = orig
    vol = np.asarray(ds.pair(name).image[0], np.float32)  # baseline FLAIR, whole volume
    seg = np.asarray(ds.pair(name).seg)

    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.5))
    titles = ["Volume at 1 mm\n(96$^3$ patch outlined)", "Target patch\n(real FLAIR)",
              "Region R\nto repaint", "Lesion mask L\n(inside R)", "Network input\n(R blanked)"]
    for i, (kind, b, pc) in enumerate(rows):
        img = b["image"][0].numpy()
        reg = b["region"][0].numpy() > 0
        les = b["lesion"][0].numpy() > 0
        zl, z = slice_of(b, pc, kind)
        lim = np.percentile(vol[vol != 0], [1, 99.7])
        sl = vol[:, :, z]
        xs, ys = np.where(sl != 0)
        side = 190  # same square window for all rows
        cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
        box = (slice(cx - side // 2, cx + side // 2), slice(cy - side // 2, cy + side // 2))
        ax = axes[i, 0]
        padded = np.pad(sl, side)  # window may leave the volume
        ax.imshow(padded[cx + side - side // 2:cx + side + side // 2,
                         cy + side - side // 2:cy + side + side // 2].T,
                  cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower")
        x0, y0 = pc[0] - 48 - (cx - side // 2), pc[1] - 48 - (cy - side // 2)
        ax.add_patch(Rectangle((x0, y0), 96, 96, fill=False, ec="#f5c518", lw=0.9))
        ax.set_ylabel(KINDS[i][1], fontsize=6.8)
        panels = [img[:, :, zl], reg[:, :, zl], les[:, :, zl], (img * ~reg)[:, :, zl]]
        for j, p in enumerate(panels, start=1):
            ax = axes[i, j]
            if j in (2, 3):
                ax.imshow(img[:, :, zl].T, cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower",
                          alpha=0.35)
                rgba = np.zeros((*p.shape[::-1], 4))
                rgba[p.T.astype(bool)] = (*plt.matplotlib.colors.to_rgb(RCOL if j == 2 else LCOL), 0.9)
                ax.imshow(rgba, origin="lower", interpolation="nearest")
            else:
                ax.imshow(p.T, cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower")
        for j in range(5):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(titles[j], fontsize=6.6, pad=3)
            for s in axes[i, j].spines.values():
                s.set_linewidth(0.5)
        print(kind, "centre", pc.tolist(), "slice", z, "R voxels", int(reg.sum()),
              "L voxels", int(les.sum()), flush=True)
    fig.tight_layout(pad=0.4, w_pad=0.2, h_pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300)


if __name__ == "__main__":
    main()
