"""One figure per Open MS cross-sectional patient: FLAIR before and after skull stripping.

Panels: raw FLAIR, FLAIR inside the Open MS brain mask (made on the T1), FLAIR inside the HD-BET
mask. The same axial slice is used in the three panels. HD-BET masks come from a folder with one
file per patient (see docs/T2/03_skull_stripping.md).

    uv run python -I scripts/figures/plot_skull_stripping.py --bet-dir path/to/hdbet_masks
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from synthsel.plotting import axial, load_ras, mark_orientation


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bet-dir", type=Path, required=True)
    ap.add_argument("--raw", type=Path, default=Path("data/raw/openms_cross_sectional"))
    ap.add_argument("--out", type=Path, default=Path("figures/skull_stripping"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for pdir in sorted((args.raw / "coregistered").iterdir()):
        if not pdir.is_dir():
            continue
        name = pdir.name
        flair, zooms = load_ras(pdir / "FLAIR.nii.gz")
        flair = flair.astype(np.float32)
        ref = load_ras(pdir / "brainmask.nii.gz")[0] > 0
        lesion = load_ras(pdir / "consensus_gt.nii.gz")[0] > 0
        bet = load_ras(next(args.bet_dir.glob(f"{name}*.nii.gz")))[0] > 0
        dice = 2 * (ref & bet).sum() / (ref.sum() + bet.sum())

        z = int(np.argmax(lesion.sum(axis=(0, 1))))  # axis 2 is S after RAS: axial slices
        asp = zooms[1] / zooms[0]  # voxels are not square in the axial plane
        vmax = np.percentile(flair[ref], 99.5)  # one display range for the three panels

        fig, ax = plt.subplots(1, 3, figsize=(11, 5))
        for a, mask, title in (
            (ax[0], None, "Before skull stripping (raw FLAIR)"),
            (ax[1], ref, "After: Open MS brain mask"),
            (ax[2], bet, f"After: HD-BET (Dice {dice:.3f})"),
        ):
            img = flair if mask is None else flair * mask
            a.imshow(axial(img, z), cmap="gray", vmin=0, vmax=vmax, aspect=asp)
            a.set_title(title, fontsize=10)
            a.axis("off")
            mark_orientation(a)
        fig.suptitle(f"Open MS cross-sectional, {name}, axial view")
        fig.tight_layout()
        fig.savefig(args.out / f"{name}.png", dpi=110)
        plt.close(fig)
        print(f"{name}: Dice {dice:.3f}")


if __name__ == "__main__":
    main()
