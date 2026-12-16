"""Compare a skull-stripping mask (e.g. HD-BET) with the brain mask provided by Open MS.

The provided mask was made on the T1, so it is a reference, not ground truth. Reports Dice,
volumes, and the volume only one of the masks contains, and saves an axial overlay.

    uv run python -I scripts/data/compare_brain_masks.py --patient 01 --bet path/to/bet_mask.nii.gz
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from synthsel.plotting import axial, load_ras, mark_orientation


def load_mask(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(path)
    return np.asanyarray(img.dataobj) > 0, img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patient", default="01")
    ap.add_argument("--bet", type=Path, required=True, help="skull-stripping brain mask to evaluate")
    ap.add_argument("--raw", type=Path, default=Path("data/raw/openms_cross_sectional"))
    ap.add_argument("--figure", type=Path, default=Path("figures/brain_mask_comparison.png"))
    args = ap.parse_args()

    src = args.raw / "coregistered" / f"patient{args.patient}"
    flair_img = nib.load(src / "FLAIR.nii.gz")
    ref, _ = load_mask(src / "brainmask.nii.gz")
    new, new_img = load_mask(args.bet)
    assert new.shape == ref.shape, f"shape {new.shape} differs from {ref.shape}"
    shift = np.abs(new_img.affine - flair_img.affine).max()  # checked in file space, before reorienting
    print(f"affine difference to the FLAIR: {shift:.4f}")

    zooms = flair_img.header.get_zooms()[:3]
    ml = lambda m: m.sum() * float(np.prod(zooms)) / 1000  # noqa: E731
    inter = (ref & new).sum()
    print(f"Dice {2 * inter / (ref.sum() + new.sum()):.4f}")
    print(f"provided mask {ml(ref):.0f} mL, new mask {ml(new):.0f} mL")
    print(f"only in provided mask {ml(ref & ~new):.0f} mL, only in new mask {ml(new & ~ref):.0f} mL")

    flair, zooms = load_ras(src / "FLAIR.nii.gz")  # figure only: reoriented to RAS, anterior up
    ref, new = load_ras(src / "brainmask.nii.gz")[0] > 0, load_ras(args.bet)[0] > 0
    z = int(np.argmax((ref ^ new).sum(axis=(0, 1))))  # axial slice where the masks differ most
    asp = zooms[1] / zooms[0]
    f, r, n = axial(flair.astype(np.float32), z), axial(ref, z), axial(new, z)
    fig, ax = plt.subplots(1, 2, figsize=(9, 5))
    ax[0].imshow(f, cmap="gray", aspect=asp)
    ax[0].contour(r, levels=[0.5], colors="cyan", linewidths=0.8)
    ax[0].contour(n, levels=[0.5], colors="yellow", linewidths=0.8)
    ax[0].set_title("Cyan: provided (T1-based). Yellow: new mask")
    ax[1].imshow(f, cmap="gray", aspect=asp)
    ax[1].imshow(np.ma.masked_where(~(r ^ n), r ^ n), cmap="autumn", alpha=0.8, aspect=asp)
    ax[1].set_title("Voxels where the masks disagree")
    for a in ax:
        a.axis("off")
        mark_orientation(a)
    fig.suptitle(f"Open MS cross-sectional, patient{args.patient}, axial view")
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=150)
    print(f"saved {args.figure}")


if __name__ == "__main__":
    main()
