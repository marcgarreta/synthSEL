"""Preprocess one Open MS cross-sectional patient (FLAIR only) and draw before and after figures.

Steps, in order (see docs/T2/02_preprocessing.md): reorient to RAS, skull stripping (an HD-BET
mask computed beforehand), N4 bias-field correction inside the brain mask, resampling to 1 mm,
rescaling to (-1, 1) inside the brain mask, lesion mask resampling, crop to the brain. The white
matter mask is not produced here: it needs SynthSeg+ or similar.

Saves flair, brain_mask and lesion_mask (same shape and affine) to --out, and two figures: the 3D
pipeline step by step and the 2D branch (central slices, padded to a square and resized to 256).

    uv run python -I scripts/data/preprocess_openms_cross.py --patient 01 --bet-mask path/to/hdbet_mask.nii.gz
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import zoom

from synthsel.plotting import axial, mark_orientation, to_ras

SHRINK = 4  # N4 is fitted on a 4x downsampled copy; the bias field is evaluated at full resolution
TARGET_MM = (1.0, 1.0, 1.0)
CROP_MARGIN = 4  # voxels kept around the brain bounding box
N_SLICES = 13  # central axial slices for the 2D branch (Ramio i Comas, 2025)
SIDE = 256


def to_sitk(volume: np.ndarray, zooms: tuple[float, ...]) -> sitk.Image:
    # sitk arrays are (z, y, x), so the (x, y, z) array is transposed
    img = sitk.GetImageFromArray(np.ascontiguousarray(volume.astype(np.float32).T))
    img.SetSpacing([float(z) for z in zooms[:3]])
    return img


def n4(flair: np.ndarray, brain: np.ndarray, zooms: tuple[float, ...]) -> np.ndarray:
    """N4 inside the brain mask; the bias field is applied to the whole volume."""
    img = to_sitk(flair, zooms)
    mask = sitk.Cast(to_sitk(brain, zooms), sitk.sitkUInt8)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.Execute(sitk.Shrink(img, [SHRINK] * 3), sitk.Shrink(mask, [SHRINK] * 3))
    corrected = img / sitk.Exp(corrector.GetLogBiasFieldAsImage(img))
    return sitk.GetArrayFromImage(corrected).T.astype(np.float32)


def resample(volume: np.ndarray, zooms: tuple[float, ...], nearest: bool = False) -> np.ndarray:
    """Resample to TARGET_MM keeping the position of the first voxel. Nearest neighbour for masks."""
    img = to_sitk(volume, zooms)
    size = [int(round(n * z / t)) for n, z, t in zip(volume.shape, zooms, TARGET_MM, strict=True)]
    out = sitk.Resample(img, size, sitk.Transform(), sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                        img.GetOrigin(), TARGET_MM, img.GetDirection(), 0.0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(out).T


def rescale(volume: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Clip at the 0.5th and 99.5th percentiles inside the brain, map linearly to (-1, 1); background -1."""
    lo, hi = np.percentile(volume[brain], [0.5, 99.5])
    out = np.clip((volume - lo) / (hi - lo), 0, 1) * 2 - 1
    out[~brain] = -1
    return out.astype(np.float32)


def bbox(mask: np.ndarray, margin: int) -> tuple[slice, slice, slice]:
    out = []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        idx = np.flatnonzero(mask.any(axis=other))
        out.append(slice(max(idx[0] - margin, 0), min(idx[-1] + margin + 1, mask.shape[axis])))
    return tuple(out)


def size_text(volume: np.ndarray, zooms: tuple[float, ...]) -> str:
    return "x".join(map(str, volume.shape)) + "\n" + " x ".join(f"{z:.3g}" for z in zooms) + " mm"


def draw(ax, image, aspect, title=None, label=None, **kw):
    ax.imshow(image, cmap="gray", aspect=aspect, **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    if label:
        ax.set_xlabel(label, fontsize=9)


def arrow(ax, text):
    ax.axis("off")
    ax.annotate("", xy=(1, 0.5), xytext=(0, 0.5), xycoords="axes fraction",
                arrowprops={"arrowstyle": "simple", "color": "#a52a1e", "mutation_scale": 40})
    ax.text(0.5, 0.62, text, ha="center", va="bottom", fontsize=9, transform=ax.transAxes)


def pipeline_figure(stages: list[dict], path: Path, title: str) -> None:
    """One column per stage (FLAIR above, lesion mask below), arrows labelled with the step."""
    n = len(stages)
    ratios = [1 if i % 2 == 0 else 0.35 for i in range(2 * n - 1)]
    fig, ax = plt.subplots(2, 2 * n - 1, figsize=(2.6 * n + 0.9 * (n - 1), 7.2),
                           gridspec_kw={"width_ratios": ratios})
    for i, st in enumerate(stages):
        col = 2 * i
        draw(ax[0, col], axial(st["flair"], st["z"]), st["aspect"], st["title"], vmin=st["vmin"], vmax=st["vmax"])
        mark_orientation(ax[0, col])
        draw(ax[1, col], axial(st["lesion"], st["z"]), st["aspect"], label=st["size"])
        if i:
            ax[1, col - 1].axis("off")
            arrow(ax[0, col - 1], st["step"])
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


def to_square(image: np.ndarray, fill: float) -> np.ndarray:
    h, w = image.shape
    side = max(h, w)
    out = np.full((side, side), fill, dtype=image.dtype)
    out[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = image
    return out


def slices_figure(flair: np.ndarray, lesion: np.ndarray, path: Path, title: str) -> None:
    """The 2D branch: central slices, then padded to a square and resized to SIDE x SIDE."""
    zc = flair.shape[2] // 2
    zs = list(range(zc - N_SLICES // 2, zc + N_SLICES // 2 + 1))

    def resized(img, mask):
        sq_i, sq_m = to_square(img, -1.0), to_square(mask.astype(np.float32), 0.0)
        f = SIDE / sq_i.shape[0]
        return np.clip(zoom(sq_i, f, order=1), -1, 1), zoom(sq_m, f, order=0) > 0.5

    fig = plt.figure(figsize=(14.5, 7.5))
    gs = fig.add_gridspec(3, 7, width_ratios=[1.25, 0.45, 1, 1, 0.45, 1, 1], height_ratios=[1, 0.35, 1])
    side = fig.add_subplot(gs[:, 0])
    sag = np.rot90(flair[flair.shape[0] // 2])
    draw(side, sag, 1.0, "3D volume",
         f"{'x'.join(map(str, flair.shape))}\nsagittal view, lines = {N_SLICES} slices")
    for z in zs:
        side.axhline(flair.shape[2] - 1 - z, color="#00bcd4", lw=0.8)

    for r, z in ((0, zs[-1]), (2, zs[0])):  # highest and lowest of the central slices
        img, msk = axial(flair, z), axial(lesion, z)
        ri, rm = resized(img, msk)
        for c, (a, b) in enumerate(((img, msk), (ri, rm))):
            col = 2 + 3 * c
            ax_i, ax_m = fig.add_subplot(gs[r, col]), fig.add_subplot(gs[r, col + 1])
            size = f"{a.shape[1]}x{a.shape[0]}" if r == 2 else None
            draw(ax_i, a, 1.0, "FLAIR" if r == 0 else None, size, vmin=-1, vmax=1)
            draw(ax_m, b, 1.0, "Lesion mask" if r == 0 else None, size)
            if r == 0:
                mark_orientation(ax_i)
    for col in (2, 5):
        dots = fig.add_subplot(gs[1, col:col + 2])
        dots.axis("off")
        dots.text(0.5, 0.5, f"⋮   x{N_SLICES}", ha="center", va="center", fontsize=20)
    for gcol, text in ((1, "Slice"), (4, "Pad to square\n& resize")):
        arrow(fig.add_subplot(gs[:, gcol]), text)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patient", default="01")
    ap.add_argument("--bet-mask", type=Path, required=True, help="HD-BET brain mask of the raw FLAIR")
    ap.add_argument("--raw", type=Path, default=Path("data/raw/openms_cross_sectional"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/openms_cross"))
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    args = ap.parse_args()

    name = f"patient{args.patient}"
    src = args.raw / "coregistered" / name
    file_img = nib.load(src / "FLAIR.nii.gz")
    flair_img = nib.as_closest_canonical(file_img)  # 1. reorient to RAS
    aff0, zooms0 = flair_img.affine, flair_img.header.get_zooms()[:3]

    def load_mask(path: Path) -> np.ndarray:
        arr = np.asanyarray(nib.load(path).dataobj).astype(np.float32)
        assert arr.shape == file_img.shape, f"{path.name}: shape differs from the FLAIR"
        # the arrays line up voxel to voxel (only a header origin may differ), so the FLAIR affine is used
        return to_ras(arr, file_img.affine)[0] > 0.5

    flair = np.asanyarray(flair_img.dataobj).astype(np.float32)
    lesion = load_mask(src / "consensus_gt.nii.gz")
    bet = load_mask(args.bet_mask)  # 2. skull stripping: HD-BET mask
    z0 = int(np.argmax(lesion.sum(axis=(0, 1))))  # slice shown in the figures: the one with most lesion

    stripped = np.where(bet, flair, 0)
    corrected = np.where(bet, n4(flair, bet, zooms0), 0)  # 3. N4 inside the brain mask
    flair1 = resample(corrected, zooms0)  # 4. 1 mm, linear
    bet1 = resample(bet, zooms0, nearest=True) > 0.5
    lesion1 = resample(lesion, zooms0, nearest=True) > 0.5  # 7. lesion mask, nearest neighbour
    norm1 = rescale(flair1, bet1)  # 5. (-1, 1) inside the brain
    box = bbox(bet1, CROP_MARGIN)  # 8. crop to the brain
    flair2, bet2, lesion2 = norm1[box], bet1[box], lesion1[box]

    z1 = int(round(z0 * zooms0[2] / TARGET_MM[2]))
    z2 = z1 - box[2].start
    vmax_raw = float(np.percentile(flair[bet], 99.5))
    asp0, asp1 = zooms0[1] / zooms0[0], TARGET_MM[1] / TARGET_MM[0]
    raw = {"vmin": 0, "vmax": vmax_raw}
    stages = [
        {"title": "Raw FLAIR", "flair": flair, "lesion": lesion, "z": z0, "aspect": asp0, **raw,
         "size": size_text(flair, zooms0)},
        {"title": "Skull stripped", "step": "HD-BET", "flair": stripped, "lesion": lesion, "z": z0,
         "aspect": asp0, **raw, "size": size_text(stripped, zooms0)},
        {"title": "N4 corrected", "step": "N4\n(SimpleITK)", "flair": corrected, "lesion": lesion, "z": z0,
         "aspect": asp0, **raw, "size": size_text(corrected, zooms0)},
        {"title": "Resampled to 1 mm", "step": "Resample\n1 mm", "flair": flair1, "lesion": lesion1, "z": z1,
         "aspect": asp1, **raw, "size": size_text(flair1, TARGET_MM)},
        {"title": "Rescaled (-1, 1)", "step": "Rescale\n(-1, 1)", "flair": norm1, "lesion": lesion1, "z": z1,
         "aspect": asp1, "vmin": -1, "vmax": 1, "size": size_text(norm1, TARGET_MM)},
        {"title": "Cropped to brain", "step": "Crop", "flair": flair2, "lesion": lesion2, "z": z2,
         "aspect": asp1, "vmin": -1, "vmax": 1, "size": size_text(flair2, TARGET_MM)},
    ]
    pipeline_figure(stages, args.figures / f"pipeline_openms_cross_{name}.png",
                    f"Open MS cross-sectional, {name}: before and after each processing step (axial view)")
    slices_figure(flair2, lesion2, args.figures / f"pipeline_2d_openms_cross_{name}.png",
                  f"Open MS cross-sectional, {name}: 2D branch (only if the method works in 2D)")

    aff1 = aff0.copy()
    aff1[:3, :3] = np.diag(TARGET_MM)  # RAS after reorientation, so the axes are positive and aligned
    aff2 = aff1.copy()
    aff2[:3, 3] = aff1[:3, 3] + aff1[:3, :3] @ np.array([s.start for s in box])
    dst = args.out / name
    dst.mkdir(parents=True, exist_ok=True)
    for fname, data, dtype in (("flair", flair2, np.float32), ("brain_mask", bet2, np.uint8),
                               ("lesion_mask", lesion2, np.uint8)):
        nib.save(nib.Nifti1Image(data.astype(dtype), aff2), dst / f"{fname}.nii.gz")

    ml = 1e-3  # mm3 to mL at 1 mm voxels
    inside = flair2[bet2]
    print(f"saved to {dst}")
    print(f"raw {flair.shape} at {tuple(round(float(z), 3) for z in zooms0)} mm -> final {flair2.shape} at 1 mm")
    print(f"brain {bet2.sum() * ml:.0f} mL, lesions {lesion2.sum() * ml:.1f} mL "
          f"(before resampling {lesion.sum() * np.prod(zooms0) * ml:.1f} mL)")
    print(f"lesion voxels inside the HD-BET mask: {100 * (lesion2 & bet2).sum() / lesion2.sum():.2f} %")
    print(f"final FLAIR inside the brain: min {inside.min():.2f}, max {inside.max():.2f}, mean {inside.mean():.2f}")
    print(f"lesion mask values: {np.unique(lesion2.astype(np.uint8))}")


if __name__ == "__main__":
    main()
