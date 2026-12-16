"""Compare the pilot FLAIR (before and after N4) with the Open MS `MNI/` FLAIR, patient by patient.

The MNI image is in another space (and winsorized), so images cannot be subtracted. Instead the
intensities inside the brain are standardised with the median and interquartile range and the
distributions are compared: Wasserstein-1 distance to the MNI distribution (lower = closer) and
peakedness, IQR / (P95 - P5), which does not depend on scale or offset (lower = more peaked, i.e.
tissue intensities more concentrated). Run scripts/data/preprocess_openms_cross.py for each patient first.

    uv run python -I scripts/data/compare_n4_mni.py --patients 01 11 19 29
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

QUANTILES = np.linspace(0.001, 0.999, 999)


def load(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(path).dataobj).astype(np.float32)


def standardise(v: np.ndarray) -> np.ndarray:
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return (v - med) / (q3 - q1)


def peakedness(v: np.ndarray) -> float:
    p5, q1, q3, p95 = np.percentile(v, [5, 25, 75, 95])
    return float((q3 - q1) / (p95 - p5))


def w1(a: np.ndarray, b: np.ndarray) -> float:
    """Wasserstein-1 distance between two samples, from their quantile functions."""
    return float(np.mean(np.abs(np.quantile(a, QUANTILES) - np.quantile(b, QUANTILES))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patients", nargs="+", default=["01", "11", "19", "29"])
    ap.add_argument("--raw", type=Path, default=Path("data/raw/openms_cross_sectional"))
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("figures/n4_vs_mni.png"))
    args = ap.parse_args()

    fig, ax = plt.subplots(1, len(args.patients), figsize=(4.5 * len(args.patients), 3.8), sharey=True)
    print(f"{'patient':8} {'W1 before':>10} {'W1 after':>10} {'peak before':>12} {'peak after':>11} {'peak MNI':>9}")
    for a, p in zip(np.atleast_1d(ax), args.patients, strict=True):
        name = f"patient{p}"
        raw_flair = load(args.raw / "coregistered" / name / "FLAIR.nii.gz")
        # in-brain voxels with signal: exact zeros (CSF nulled by FLAIR) are left out, as in the MNI image
        brain = (load(args.raw / "coregistered" / name / "brainmask.nii.gz") > 0) & (raw_flair > 0)
        before = raw_flair[brain]
        after = load(args.processed / f"sub-{p}" / "flair.nii.gz")[brain]  # N4, then Z-score
        mni_path = next((args.raw / "MNI" / name).glob("FLAIR_*.nii.gz"))
        mni_img = load(mni_path)
        mni = mni_img[mni_img != 0]

        b, af, m = standardise(before), standardise(after), standardise(mni)
        print(f"{name:8} {w1(b, m):10.3f} {w1(af, m):10.3f} {peakedness(before):12.3f} "
              f"{peakedness(after):11.3f} {peakedness(mni):9.3f}")
        for v, label in ((b, "raw (before N4)"), (af, "after N4"), (m, "MNI reference")):
            a.hist(v, bins=120, range=(-3.5, 4), density=True, histtype="step", label=label)
        a.set_title(name)
        a.set_xlabel("Standardised intensity")
    np.atleast_1d(ax)[0].set_ylabel("Density")
    np.atleast_1d(ax)[0].legend(fontsize=8)
    fig.suptitle("Intensity inside the brain: raw, after N4 and MNI reference")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
