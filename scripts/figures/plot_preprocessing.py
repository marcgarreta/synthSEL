"""Figure of the preprocessing actually used, on real data (Materials and methods, Preprocessing).

Row 1, one ImaginEM pair: delivered baseline and follow-up FLAIR -> resampled to 1 mm and
cropped to the brain (4-voxel margin) -> each image z-scored inside the brain. Row 2: intensity
histograms of the brain voxels, baseline against follow-up, before and after the z-score (the
follow-up of most pairs is capped at 256, the baseline is not). Row 3, one MSSEG-2 patient: raw
FLAIR -> HD-BET brain mask -> resampled to 1 mm -> z-scored. Same code paths and parameters as
`synthsel.data.imaginem` and `scripts/synthesis/make_newlesion_cases.py`.

    uv run --extra viz python -I scripts/figures/plot_preprocessing.py \
        --pair FIS_005_01 --msseg2 013 --out figures/preprocessing_pipeline
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

from synthsel.data.imaginem import brain_bbox, resample_pair, zscore


def axial(vol: np.ndarray, k: int, flip_x: bool = False) -> np.ndarray:
    """Axial slice for display: anterior up; patient right on the left (radiological)."""
    s = vol[:, :, k]
    return (s[::-1] if flip_x else s).T


def show(ax, img, title, sub, vmin=None, vmax=None, mask=None, mask_color=(1, 0.85, 0), aspect=1.0):
    ax.imshow(
        img,
        cmap="gray",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        aspect=aspect,
    )
    if mask is not None and mask.any():
        rgba = np.zeros((*mask.shape, 4))
        rgba[mask] = (*mask_color, 0.55)
        ax.imshow(rgba, origin="lower", interpolation="nearest", aspect=aspect)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel(sub, fontsize=7.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.02, 0.5, "R", color="yellow", fontsize=7, transform=ax.transAxes, va="center")
    ax.text(0.95, 0.5, "L", color="yellow", fontsize=7, transform=ax.transAxes, va="center")


def fmt(shape, spacing) -> str:
    return f"{'x'.join(map(str, shape))}\n{' x '.join(f'{s:.2f}' for s in spacing)} mm"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=Path("data/raw/imaginem_longitudinal"))
    ap.add_argument("--pair", default="FIS_005_01")
    ap.add_argument("--msseg2-raw", type=Path, default=Path("data/raw/msseg2_longitudinal"))
    ap.add_argument("--msseg2-masks", type=Path, default=Path("data/interim/msseg2_hdbet"))
    ap.add_argument("--msseg2", default="013")
    ap.add_argument("--out", type=Path, default=Path("figures/preprocessing_pipeline"))
    args = ap.parse_args()

    # ---------------------------------------------------------------- ImaginEM pair
    d = args.raw / args.pair
    img = nib.load(d / f"{args.pair}_flair_baseline.nii.gz")
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    vols = {
        k: np.asanyarray(nib.load(d / f"{args.pair}_{k}.nii.gz").dataobj).astype(np.float32)
        for k in ("flair_baseline", "t1_baseline", "flair_followup", "t1_followup", "seg")
    }
    brain = np.zeros(vols["seg"].shape, bool)
    for k in ("flair_baseline", "t1_baseline", "flair_followup", "t1_followup"):
        brain |= vols[k] != 0
    seg = np.rint(vols["seg"])
    k = int(np.argmax((seg == 2).sum((0, 1))))  # axial slice with most new-lesion voxels
    # the cache's own resampling (synthsel.data.imaginem.resample_pair), then crop and z-score
    rv, _, rsp = resample_pair(vols, img.affine, spacing, 1.0)
    rbrain = np.zeros(rv["seg"].shape, bool)
    for key in ("flair_baseline", "t1_baseline", "flair_followup", "t1_followup"):
        rbrain |= rv[key] != 0
    box = brain_bbox(rbrain)
    zb, _, _ = zscore(rv["flair_baseline"], rv["flair_baseline"] != 0)
    zf, _, _ = zscore(rv["flair_followup"], rv["flair_followup"] != 0)
    kc = int(round((k + 0.5) * spacing[2] / rsp[2] - 0.5)) - box[2].start
    crop = lambda v: v[box]  # noqa: E731
    shape_c = tuple(s.stop - s.start for s in box)

    # ---------------------------------------------------------------- MSSEG-2 patient
    md = args.msseg2_raw / args.msseg2
    m_img = nib.as_closest_canonical(nib.load(md / "flair_time01_on_middle_space.nii.gz"))
    m_sp = np.asarray(m_img.header.get_zooms()[:3], float)
    m_raw = np.asanyarray(m_img.dataobj).astype(np.float32)
    m_bet = (
        np.asanyarray(
            nib.as_closest_canonical(
                nib.load(args.msseg2_masks / f"{args.msseg2}_time01_bet.nii.gz")
            ).dataobj
        )
        > 0.5
    )
    factor = m_sp / 1.0
    m_res = zoom(m_raw, factor, order=1)
    m_bet_res = zoom(m_bet.astype(np.float32), factor, order=1) > 0.5
    m_box = brain_bbox(m_bet_res)
    m_z, _, _ = zscore(m_res, m_bet_res)
    mk = int(np.argmax(m_bet.sum((0, 1))))  # largest axial brain section
    m_aspect = m_sp[1] / m_sp[0]  # axial slice shown as rows = y, columns = x
    mk_res = int(round(mk * factor[2]))

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(12.5, 8.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 0.72, 1], hspace=0.65, wspace=0.12)
    p99 = np.percentile(vols["flair_baseline"][brain], 99.5)

    ax = fig.add_subplot(gs[0, 0])
    show(
        ax,
        axial(vols["flair_baseline"], k),
        "Delivered baseline FLAIR",
        fmt(vols["seg"].shape, spacing),
        0,
        p99,
        mask=axial(seg == 1, k),
    )
    ax = fig.add_subplot(gs[0, 1])
    show(
        ax,
        axial(vols["flair_followup"], k),
        "Delivered follow-up FLAIR",
        fmt(vols["seg"].shape, spacing),
        0,
        np.percentile(vols["flair_followup"][brain], 99.5),
        mask=axial(seg == 2, k),
        mask_color=(1, 0.2, 0.2),
    )
    ax = fig.add_subplot(gs[0, 2])
    show(
        ax,
        axial(crop(rv["flair_baseline"]), kc),
        "Resampled to 1 mm, cropped\nto the brain (4-voxel margin)",
        fmt(shape_c, rsp),
        0,
        p99,
    )
    ax = fig.add_subplot(gs[0, 3])
    show(
        ax,
        axial(crop(zb), kc),
        "Z-scored inside the brain\n(each image on its own)",
        fmt(shape_c, rsp) + "\nwindow z = -3 to 5",
        -3,
        5,
    )

    own_b, own_f = vols["flair_baseline"] != 0, vols["flair_followup"] != 0  # z-score support
    vb, vf = vols["flair_baseline"][own_b], vols["flair_followup"][own_f]
    ax = fig.add_subplot(gs[1, 0:2])
    bins = np.linspace(0, max(vb.max(), vf.max()), 120)
    ax.hist(vb, bins, histtype="step", lw=1.4, label=f"baseline (max {vb.max():.0f})", density=True)
    ax.hist(
        vf, bins, histtype="step", lw=1.4, label=f"follow-up (max {vf.max():.0f})", density=True
    )
    ax.set_title("Delivered FLAIR intensities in the brain", fontsize=9, fontweight="bold")
    ax.set_xlabel("intensity (as delivered)", fontsize=8)
    ax.set_yticks([])
    ax.legend(fontsize=7.5, frameon=False)
    ax = fig.add_subplot(gs[1, 2:4])
    bins = np.linspace(-4, 4, 120)
    ax.hist(
        zb[rv["flair_baseline"] != 0], bins, histtype="step", lw=1.4, label="baseline", density=True
    )
    ax.hist(
        zf[rv["flair_followup"] != 0],
        bins,
        histtype="step",
        lw=1.4,
        label="follow-up",
        density=True,
    )
    ax.set_title("After the z-score", fontsize=9, fontweight="bold")
    ax.set_xlabel("z-score", fontsize=8)
    ax.set_yticks([])
    ax.legend(fontsize=7.5, frameon=False)

    mp = np.percentile(m_raw[m_bet], 99.5)
    ax = fig.add_subplot(gs[2, 0])
    show(
        ax,
        axial(m_raw, mk, flip_x=True),
        f"MSSEG-2 ({args.msseg2}, time 1): raw FLAIR\n(not skull-stripped)",
        fmt(m_raw.shape, m_sp),
        0,
        mp,
        aspect=m_aspect,
    )
    ax = fig.add_subplot(gs[2, 1])
    show(
        ax,
        axial(m_raw * m_bet, mk, flip_x=True),
        "HD-BET brain mask applied",
        fmt(m_raw.shape, m_sp),
        0,
        mp,
        aspect=m_aspect,
    )
    ax = fig.add_subplot(gs[2, 2])
    show(
        ax,
        axial(m_res * m_bet_res, mk_res, flip_x=True),
        "Resampled to 1 mm",
        fmt(m_res.shape, (1.0, 1.0, 1.0)),
        0,
        mp,
    )
    ax = fig.add_subplot(gs[2, 3])
    show(
        ax,
        axial(m_z[m_box], mk_res - m_box[2].start, flip_x=True),
        "Z-scored and cropped",
        fmt(m_z[m_box].shape, (1.0, 1.0, 1.0)) + "\nwindow z = -3 to 5",
        -3,
        5,
    )

    fig.text(
        0.5,
        0.965,
        f"ImaginEM pair {args.pair} (test split): yellow = pre-existing lesions, red = new lesions",
        ha="center",
        fontsize=9,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(
        "wrote",
        args.out.with_suffix(".pdf"),
        "| axial slice",
        k,
        "| crop",
        shape_c,
        "| MSSEG-2 resampled",
        m_res.shape,
    )


if __name__ == "__main__":
    main()
