"""Plot one axial slice per dataset, with the lesion mask and from a case without lesions.

Neither dataset has healthy subjects, so the "no lesions" figures use the least affected case:
an Open MS patient in a slice with no lesion voxel, and an MSSEG-2 patient without new lesions
(who may still have old ones). Open MS cross-sectional has a brain mask; MSSEG-2 does not (its
masks are new lesions only, so they are drawn on the second time point). Images are reoriented
to RAS so that anterior is up and the patient's right is on the right of the image.

    uv run python -I scripts/figures/plot_examples.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from synthsel.plotting import axial, load_ras, mark_orientation


def load(path: Path) -> tuple[np.ndarray, tuple[float, ...]]:
    volume, zooms = load_ras(path)
    return volume.astype(np.float32), zooms


def show(ax, flair, aspect, title, brain=None, lesion=None, lesion_only=False):
    ax.imshow(lesion if lesion_only else flair, cmap="gray", aspect=aspect)
    if not lesion_only:
        if brain is not None:
            ax.contour(brain, levels=[0.5], colors="cyan", linewidths=0.8)
        if lesion is not None:
            ax.contour(lesion, levels=[0.5], colors="red", linewidths=0.8)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    mark_orientation(ax)


def save(fig, title, path):
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def openms(root: Path, patient: str, clean: str, out: Path) -> None:
    def case(pid):
        name = f"patient{pid}"
        flair, zooms = load(root / "raw" / name / "FLAIR.nii.gz")
        brain, _ = load(root / "coregistered" / name / "brainmask.nii.gz")
        lesion, _ = load(root / "raw" / name / "consensus_gt.nii.gz")
        return flair, brain > 0, lesion > 0, zooms

    flair, brain, lesion, zooms = case(clean)
    free = (lesion.sum(axis=(0, 1)) == 0) & (brain.sum(axis=(0, 1)) > 0)
    z = int(np.argmax(np.where(free, brain.sum(axis=(0, 1)), -1)))  # biggest slice with no lesion
    f, b = axial(flair, z), axial(brain, z)
    asp = zooms[1] / zooms[0]  # voxels are not square in the axial plane
    fig, ax = plt.subplots(1, 3, figsize=(10, 4))
    show(ax[0], f, asp, "Raw FLAIR")
    show(ax[1], f, asp, "Brain mask (1 = brain)", lesion=b, lesion_only=True)
    show(ax[2], f, asp, "FLAIR + brain mask (cyan)", brain=b)
    save(fig, f"Open MS cross-sectional, patient{clean}, axial slice {z}, slice without lesions",
         out / "openms_cross_no_lesions.png")

    flair, brain, lesion, zooms = case(patient)
    z = int(np.argmax(lesion.sum(axis=(0, 1))))  # axis 2 is S: axial slices
    f, b, m = (axial(a, z) for a in (flair, brain, lesion))
    fig, ax = plt.subplots(1, 3, figsize=(10, 4))
    show(ax[0], f, asp, "Raw FLAIR")
    show(ax[1], f, asp, "Lesion mask (1 = lesion)", lesion=m, lesion_only=True)
    show(ax[2], f, asp, "FLAIR + brain (cyan) + lesions (red)", brain=b, lesion=m)
    save(fig, f"Open MS cross-sectional, patient{patient}, axial slice {z}, with lesions",
         out / "openms_cross_with_lesions.png")


def msseg2(root: Path, patient: str, clean: str, out: Path) -> None:
    t1, zooms = load(root / clean / "flair_time01_on_middle_space.nii.gz")
    t2, _ = load(root / clean / "flair_time02_on_middle_space.nii.gz")
    signal = np.flatnonzero(t1.mean(axis=(0, 1)) > 0.1 * t1.mean(axis=(0, 1)).max())
    z = int(signal[int(0.65 * len(signal))])  # ventricle level, above the cerebellum
    asp = zooms[1] / zooms[0]
    fig, ax = plt.subplots(1, 2, figsize=(7, 4))
    show(ax[0], axial(t1, z), asp, "FLAIR time 1")
    show(ax[1], axial(t2, z), asp, "FLAIR time 2")
    save(fig, f"MSSEG-2, {clean}, axial slice {z}, no new lesions", out / "msseg2_no_lesions.png")

    d = root / patient
    t1, zooms = load(d / "flair_time01_on_middle_space.nii.gz")
    t2, _ = load(d / "flair_time02_on_middle_space.nii.gz")
    lesion, _ = load(d / "ground_truth.nii.gz")
    assert lesion.shape == t2.shape, "ground_truth is not on the FLAIR grid"
    z = int(np.argmax((lesion > 0).sum(axis=(0, 1))))
    f1, f2, m = (axial(a, z) for a in (t1, t2, lesion > 0))
    asp = zooms[1] / zooms[0]
    fig, ax = plt.subplots(1, 3, figsize=(10, 4))
    show(ax[0], f1, asp, "FLAIR time 1")
    show(ax[1], f2, asp, "New-lesion mask (1 = new lesion)", lesion=m, lesion_only=True)
    show(ax[2], f2, asp, "FLAIR time 2 + new lesions (red)", lesion=m)
    save(fig, f"MSSEG-2, {patient}, axial slice {z}, with new lesions", out / "msseg2_with_lesions.png")


def card(root: Path, openms_patient: str, msseg2_patient: str, out: Path) -> None:
    """One column per dataset: raw FLAIR, lesion mask and intensity histogram (no slice number)."""
    o, m = root / "openms_cross_sectional", root / "msseg2_longitudinal"
    cases = []
    for label, flair_p, lesion_p in (
        (f"Open MS, patient{openms_patient}", o / "raw" / f"patient{openms_patient}" / "FLAIR.nii.gz",
         o / "raw" / f"patient{openms_patient}" / "consensus_gt.nii.gz"),
        (f"MSSEG-2, {msseg2_patient}, time 2", m / msseg2_patient / "flair_time02_on_middle_space.nii.gz",
         m / msseg2_patient / "ground_truth.nii.gz"),
    ):
        flair, zooms = load(flair_p)
        lesion, _ = load(lesion_p)
        cases.append((label, flair, lesion > 0, zooms))

    fig, ax = plt.subplots(3, 2, figsize=(8, 11), gridspec_kw={"height_ratios": [1, 1, 0.8]})
    for j, (label, flair, lesion, zooms) in enumerate(cases):
        z = int(np.argmax(lesion.sum(axis=(0, 1))))
        asp = zooms[1] / zooms[0]
        f, m_ = axial(flair, z), axial(lesion, z)
        show(ax[0, j], f, asp, f"({'ab'[j]}) FLAIR image ({label})")
        show(ax[1, j], f, asp, f"({'cd'[j]}) Lesion mask ({label})", lesion=m_, lesion_only=True)
        vox = flair[flair > 0]  # non-zero voxels of the whole volume, raw intensity units
        ax[2, j].hist(vox, bins=100, range=(0, np.percentile(vox, 99.9)), color="steelblue")
        ax[2, j].set_title(f"({'ef'[j]}) Intensity histogram ({label})", fontsize=9)
        ax[2, j].set_xlabel("Intensity (raw units)")
        ax[2, j].set_ylabel("Voxels")
        ax[2, j].grid(alpha=0.3)
    for a in ax[2]:
        a.ticklabel_format(axis="y", style="plain")  # avoids the 1e6 offset label
    fig.suptitle("Raw FLAIR, before normalization (axial view)", fontsize=13)
    fig.tight_layout()
    path = out / "dataset_examples.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openms-patient", default="01")
    ap.add_argument("--openms-clean", default="29", help="least affected patient")
    ap.add_argument("--msseg2-patient", default="039")
    ap.add_argument("--msseg2-clean", default="015", help="patient without new lesions")
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args()
    openms(args.raw / "openms_cross_sectional", args.openms_patient, args.openms_clean, args.out)
    msseg2(args.raw / "msseg2_longitudinal", args.msseg2_patient, args.msseg2_clean, args.out)
    card(args.raw, args.openms_patient, args.msseg2_patient, args.out)


if __name__ == "__main__":
    main()
