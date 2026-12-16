"""Lesion-filling figure: zoomed fillings and error maps on real lesion-free references.

For each test set (ImaginEM new lesions and LEMON in T1; MSSEG-2 in FLAIR when its synthSEL
results exist) two rows are drawn on the axial slice with the most filled voxels:

* top: a crop around the filled voxels of the image with lesions, the lesion-free reference and
  the output of every method (FSL, NiftySeg, FastSurfer-LIT, and synthSEL with FLAIR + T1 input as
  the mean of 8 samples), with the case's RMSE inside the filled voxels below each panel;
* bottom: the whole slice with the crop marked, the filled voxels on the reference, and the
  error of every method (output minus reference) in the filled voxels and 2 voxels around them.

The crop is centred on the largest group of filled voxels of the slice.

The case of each set is the one whose synthSEL (mean of 8) error is closest to the median of
its set (a fixed rule); one more ImaginEM row shows the case where synthSEL beats the best of FSL,
NiftySeg and FastSurfer-LIT by the largest margin. BrainWeb is left out on purpose (a single synthetic phantom; its values
are in the table).

    uv run --extra viz python -I scripts/figures/plot_filling.py --results results/filling

Writes TFM_marcgarretabasora_M3/figures/filling_examples.pdf (and a PNG next to the results).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "TFM_marcgarretabasora_M3" / "figures"
SYNTH = "synthsel_mean"  # synthSEL output shown: the mean of 8 samples (stated in the caption)
COLS = [("fsl", "FSL"), ("niftyseg", "NiftySeg"), ("lit", "FastSurfer-LIT"), (SYNTH, "synthSEL")]
# (folder, label, contrast index in the slices: 0 FLAIR, 1 T1, case rule)
SETS = [("imaginem", "ImaginEM", 1, "median"), ("imaginem", "ImaginEM, best\nfor synthSEL", 1, "best"),
        ("lemon", "LEMON", 1, "median"), ("msseg2", "MSSEG-2", 0, "median")]
CLASSICAL = ("fsl", "niftyseg", "lit")
CNAME = {0: "FLAIR", 1: "T1"}
ERR_MAX = 1.5  # z-units, symmetric range of the error maps


def errors(folder: Path, method: str, contrast: str, key: str = "rmse") -> dict[str, float]:
    p = folder / method / "per_case.csv"
    if not p.exists():
        return {}
    with open(p) as f:
        return {r["case"]: float(r[key]) for r in csv.DictReader(f) if r["contrast"] == contrast}


def slices(folder: Path, method: str) -> dict:
    p = folder / method / "slices.npz"
    return dict(np.load(p)) if p.exists() else {}


def median_case(folder: Path, contrast: str) -> str | None:
    e = errors(folder, SYNTH, contrast)
    if not e:
        return None
    m = float(np.median(list(e.values())))
    return min(e, key=lambda c: abs(e[c] - m))


def best_case(folder: Path, contrast: str) -> str | None:
    """The case where synthSEL (mean of 8) beats the best classical filler by the most."""
    s = errors(folder, SYNTH, contrast)
    others = [errors(folder, m, contrast) for m in CLASSICAL]
    common = [c for c in s if all(c in o for o in others)]
    if not common:
        return None
    return min(common, key=lambda c: s[c] - min(o[c] for o in others))


def crop_box(mask: np.ndarray, pad: int = 12, least: int = 32):
    """Square box around the largest connected group of filled voxels, clipped to the image."""
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        mask = lab == 1 + int(np.argmax(sizes))
    xs, ys = np.where(mask)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    half = max(least, xs.max() - xs.min() + 2 * pad, ys.max() - ys.min() + 2 * pad) // 2
    x0 = int(np.clip(cx - half, 0, mask.shape[0] - 2 * half))
    y0 = int(np.clip(cy - half, 0, mask.shape[1] - 2 * half))
    return slice(x0, x0 + 2 * half), slice(y0, y0 + 2 * half)


def clean(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "filling")
    args = ap.parse_args()
    mpl.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42})
    sets = []
    for name, label, c, rule in SETS:
        folder = args.results / name
        pick = median_case if rule == "median" else best_case
        case = pick(folder, CNAME[c].lower()) if folder.exists() else None
        missing = [m for m, _ in COLS if (folder / m / "per_case.csv").exists()
                   and not (folder / m / "slices.npz").exists()]
        if case and missing:  # numbers but no images (e.g. not copied yet): leave the row out
            print(f"skipping {label}: no slices for {', '.join(missing)}")
            continue
        if case:
            sets.append((folder, label, c, case))

    ncol = 2 + len(COLS)
    w = 17 / 2.54
    fig = plt.figure(figsize=(w, w / ncol * 2.45 * len(sets) + 0.35))
    outer = fig.add_gridspec(len(sets) + 1, 1, height_ratios=[1] * len(sets) + [0.06],
                             hspace=0.12)
    grey, err_im = "gray", None
    for i, (folder, label, c, case) in enumerate(sets):
        g = outer[i].subgridspec(2, ncol, wspace=0.04, hspace=0.30)
        inp = dict(np.load(folder / "inputs" / "slices.npz"))[case].astype(np.float32)
        img, ref, fill, brain = inp[c], inp[2 + c], inp[4] > 0, inp[5] > 0
        box = crop_box(fill)
        near = ndimage.binary_dilation(fill, iterations=2)
        lo, hi = np.percentile(ref[brain], [0.5, 99.5])
        contrast = CNAME[c].lower()

        def show(ax, a, _lo=lo, _hi=hi, _box=box, _brain=brain):
            a = np.where(_brain, a, _lo)
            ax.imshow(np.rot90(a[_box]), cmap=grey, vmin=_lo, vmax=_hi, interpolation="nearest")
            clean(ax)

        top = [fig.add_subplot(g[0, j]) for j in range(ncol)]
        bot = [fig.add_subplot(g[1, j]) for j in range(ncol)]
        show(top[0], img)
        show(top[1], ref)
        unf = errors(folder, "unfilled", contrast).get(case)
        top[0].set_xlabel(f"not filled {unf:.2f}" if unf is not None else "", fontsize=6, labelpad=2)
        top[1].set_xlabel("reference", fontsize=6, labelpad=2)
        top[0].set_ylabel(f"{label}, {CNAME[c]}\n{case}", fontsize=6.5)

        # bottom-left: whole slice with the crop, and the filled voxels on the reference
        whole = np.where(brain, img, lo)
        bot[0].imshow(np.rot90(whole), cmap=grey, vmin=lo, vmax=hi, interpolation="nearest")
        h, wd = whole.shape
        x0, y0 = box[0].start, box[1].start
        side = box[0].stop - box[0].start
        # rot90 maps (x, y) -> (col = x, row = W - 1 - y)
        bot[0].add_patch(Rectangle((x0 - 0.5, wd - (y0 + side) - 0.5), side, side, fill=False,
                                   lw=0.8, ec="#e8a33d"))
        clean(bot[0])
        bot[0].set_xlabel("whole slice", fontsize=6, labelpad=2)
        show(bot[1], ref)
        m = np.ma.masked_where(~fill, fill.astype(float))
        bot[1].imshow(np.rot90(m[box]), cmap=mpl.colors.ListedColormap(["#e8a33d"]),
                      alpha=0.55, interpolation="nearest")
        bot[1].set_xlabel("filled voxels", fontsize=6, labelpad=2)

        for j, (meth, title) in enumerate(COLS):
            a_top, a_bot = top[2 + j], bot[2 + j]
            sl = slices(folder, meth).get(case)
            err = errors(folder, meth, contrast).get(case)
            if sl is None or err is None or np.isnan(sl[c]).all():
                for a in (a_top, a_bot):
                    clean(a)
                a_top.text(0.5, 0.5, "needs T1" if c == 0 else "not run", ha="center",
                           va="center", fontsize=6, color="#888888", transform=a_top.transAxes)
                continue
            out = sl[c].astype(np.float32)
            show(a_top, out)
            a_top.set_xlabel(f"RMSE {err:.2f}", fontsize=6, labelpad=2)
            d = np.ma.masked_where(~near, out - ref)
            cmap = mpl.colormaps["RdBu_r"].copy()
            cmap.set_bad("#e6e6e6")
            err_im = a_bot.imshow(np.rot90(d[box]), cmap=cmap, vmin=-ERR_MAX, vmax=ERR_MAX,
                                  interpolation="nearest")
            a_bot.contour(np.rot90(fill[box]).astype(float), levels=[0.5], colors="k",
                          linewidths=0.4)
            clean(a_bot)
        if i == 0:
            for ax, t in zip(top, ["With lesions", "Lesion-free", *[t for _, t in COLS]],
                             strict=True):
                ax.set_title(t, fontsize=7)

    if err_im is not None:
        cg = outer[-1].subgridspec(1, ncol, wspace=0.04)
        cax = fig.add_subplot(cg[0, 3:6])
        cb = fig.colorbar(err_im, cax=cax, orientation="horizontal")
        cb.set_label("method minus reference (z-units), filled voxels and 2 voxels around them;\n"
                     "black line: filled voxels", fontsize=6)
        cb.ax.tick_params(labelsize=6, length=2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "filling_examples.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.results / "filling_examples.png", dpi=200, bbox_inches="tight")
    print(f"wrote {OUT / 'filling_examples.pdf'}: " + ", ".join(f"{s[1]} {s[3]}" for s in sets))


if __name__ == "__main__":
    main()
