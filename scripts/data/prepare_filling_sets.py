"""Build the lesion-filling test cases that have an exact lesion-free reference.

Each case is a folder with the image with lesions and its lesion-free reference, channels
(FLAIR, T1), z-scored with the reference's brain statistics (missing contrast = zeros), the
voxels to fill and the brain mask, read by `scripts/evaluation/evaluate_filling.py`:

    image.npy      (2, X, Y, Z) float16   image with lesions
    reference.npy  (2, X, Y, Z) float16   the same brain without lesions
    fill.npy       (X, Y, Z) uint8        voxels every method fills. BrainWeb: the crisp lesions
                                          (--margin 0, as MSRepaint, FSL and LIT fill the lesion
                                          mask itself; a margin reaches the ventricles next to
                                          the periventricular lesions, where FSL by design
                                          paints white matter). LEMON: lesions plus 1 voxel,
                                          because the renderer smooths a 1-voxel band around
                                          the painted lesions (all inside white matter)
    brain.npy      (X, Y, Z) uint8
    meta.json      spacing, available contrasts, raw mean/std per channel, provenance

brainweb   BrainWeb (Cocosco et al., 1997; Collins et al., 1998), T1 only, 1 mm, as in the
           lesion-filling test of MSRepaint (Zhang J. et al., 2025, Fig. 4). The precomputed
           MS phantom (moderate lesions, "AI" protocol) and the normal phantom ("ICBM"
           protocol) differ slightly in scaling, so the noise-free versions (pn0, rf0) are
           used: the normal phantom is mapped linearly onto the MS one (fit on brain voxels
           more than 3 voxels from any lesion; residual ~0.3 % of white matter), then the SAME
           Rician noise (3 % of the white-matter mean, BrainWeb's "relative to the brightest
           tissue") is added to both, so outside the lesions the two images are identical.
           Lesion-to-NAWM contrast is varied by a gamma transformation of the lesion voxels
           (crisp lesion label) on the 0-4095 scale, I -> 4095 (I / 4095)^gamma, gamma = 1.0,
           1.25, 1.5 (MSRepaint does not state where it applies gamma; here only inside the
           lesions, so the reference is unchanged).
lemon      LEMON healthy adults (Babayan et al., 2019): 3D FLAIR (HD-BET brain mask) and the
           MP2RAGE T1w registered rigidly to it (FSL flirt, 6 dof, normalised mutual
           information), both resampled to 1 mm. The lesion masks of one ImaginEM training
           follow-up (all lesions; donors with >= --min-donor-voxels lesion voxels) are
           registered affinely (flirt, 12 dof) to the LEMON FLAIR,
           kept inside white matter (FSL FAST on the T1, partial volume > 0.5) and painted
           with the heuristic renderer (`dynamics.render`) using that donor's own median
           FLAIR and T1 lesion contrast. The original LEMON scan is the reference.

    uv run python -I scripts/data/prepare_filling_sets.py brainweb --raw data/raw/brainweb \
        --out data/interim/filling/brainweb
    uv run python -I scripts/data/prepare_filling_sets.py lemon --raw data/raw/lemon/MRI_Raw \
        --masks data/interim/lemon_hdbet --donors data/raw/imaginem_longitudinal \
        --donor-cache data/interim/imaginem_cache --n 15 --out data/interim/filling/lemon

FSL (`flirt`, `fast`) is found as in `dynamics.external_fillers` (scripts/data/setup_external_fillers.sh).
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation

from synthsel.data.imaginem import load_cached
from synthsel.dynamics.evolution import EvolutionStep, components
from synthsel.dynamics.external_fillers import find_fsl, fsl_env
from synthsel.dynamics.render import estimate_contrast, render_step
from synthsel.synthesis.copy_paste import STRUCT_26

BW_SHAPE = (181, 217, 181)  # zspace, yspace, xspace


def save_case(out: Path, image: np.ndarray, reference: np.ndarray, fill: np.ndarray,
              brain: np.ndarray, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", image.astype(np.float16))
    np.save(out / "reference.npy", reference.astype(np.float16))
    np.save(out / "fill.npy", fill.astype(np.uint8))
    np.save(out / "brain.npy", brain.astype(np.uint8))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def zscore_with(vol: np.ndarray, brain: np.ndarray, mean: float, std: float) -> np.ndarray:
    return np.where(brain, (vol - mean) / std, 0.0).astype(np.float32)


# ------------------------------------------------------------------ BrainWeb
def _bw(path: Path, dtype: str) -> np.ndarray:
    """BrainWeb raw volume (z, y, x; x = left->right) -> (x, y, z) in LAS like ImaginEM."""
    a = np.frombuffer(gzip.open(path).read(), dtype=dtype).reshape(BW_SHAPE)
    return np.ascontiguousarray(a.transpose(2, 1, 0)[::-1]).astype(np.float32)


def brainweb(args: argparse.Namespace) -> None:
    ms = _bw(args.raw / "t1_msles2_pn0_rf0.rawb.gz", "<u2")
    normal = _bw(args.raw / "t1_normal_pn0_rf0.rawb.gz", "<u2")
    crisp = _bw(args.raw / "phantom_msles2_crisp.rawb.gz", "u1").astype(np.uint8)
    lesion = crisp == 10
    brain = np.isin(crisp, (1, 2, 3, 8, 10))
    far = brain & ~binary_dilation(lesion, STRUCT_26, iterations=3)
    a, b = np.polyfit(normal[far].astype(np.float64), ms[far].astype(np.float64), 1)
    ref_clean = np.where(normal > 0, a * normal + b, 0.0)
    resid = np.abs(ms[far] - ref_clean[far]).mean()
    wm = float(ref_clean[(crisp == 3) & far].mean())
    rng = np.random.default_rng(args.seed)
    sigma = args.noise * wm
    n1, n2 = (rng.normal(0, sigma, ms.shape).astype(np.float32) for _ in range(2))

    def rician(x: np.ndarray) -> np.ndarray:
        return np.sqrt((x + n1) ** 2 + n2**2)

    ref = rician(ref_clean)
    mean, std = float(ref[brain].mean()), float(ref[brain].std())
    fill = (binary_dilation(lesion, STRUCT_26, iterations=args.margin) if args.margin else
            lesion) & brain
    for g in args.gamma:
        les = ms.copy()
        les[lesion] = 4095.0 * (np.clip(les[lesion], 0, None) / 4095.0) ** g
        img = rician(les)
        zero = np.zeros_like(ref)
        meta = {"set": "brainweb", "spacing": [1.0, 1.0, 1.0], "available": [False, True],
                "raw": [None, {"mean": mean, "std": std}], "gamma": g,
                "normal_to_ms_fit": [float(a), float(b)], "fit_residual": float(resid),
                "noise_sigma": float(sigma), "seed": args.seed,
                "lesion_voxels": int(lesion.sum()), "fill_voxels": int(fill.sum())}
        name = f"BW_g{g:.2f}"
        save_case(args.out / name, np.stack([zero, zscore_with(img, brain, mean, std)]),
                  np.stack([zero, zscore_with(ref, brain, mean, std)]), fill, brain, meta)
        print(f"{name}: lesion {int(lesion.sum())} vox, fill {int(fill.sum())}, "
              f"lesion/WM {np.median(img[lesion]) / wm:.2f}", flush=True)
    print(f"normal -> MS fit a={a:.4f} b={b:.1f}, residual {resid:.1f} ({100 * resid / wm:.2f} % "
          f"of WM)")


# ------------------------------------------------------------------ LEMON
def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, env=fsl_env(cmd[0]))
    if r.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {r.stderr or r.stdout}")


def lemon(args: argparse.Namespace) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_scans import load, resample  # same reorientation and resampling as the caches

    flirt, fast = find_fsl("flirt"), find_fsl("fast")
    donors = [p for p in json.loads((args.donor_cache / "splits.json").read_text())["train"]
              if int((np.load(args.donor_cache / p / "seg.npy", mmap_mode="r") > 0).sum())
              >= args.min_donor_voxels]
    rng = np.random.default_rng(args.seed)
    subjects = sorted(p.name[: -len("_bet.nii.gz")] for p in args.masks.glob("sub-*_bet.nii.gz"))
    done = 0
    for sub in subjects:
        if done >= args.n:
            break
        anat = args.raw / sub / "ses-01" / "anat"
        flair_p = anat / f"{sub}_ses-01_acq-highres_FLAIR.nii.gz"
        t1_p = anat / f"{sub}_ses-01_acq-mp2rage_T1w.nii.gz"
        if not (flair_p.exists() and t1_p.exists()):
            continue
        name = f"LEMON_{sub[4:]}"
        if (args.out / name / "meta.json").exists():
            done += 1
            continue
        donor = donors[int(rng.integers(len(donors)))]
        with tempfile.TemporaryDirectory(prefix="lemonfill_") as tmp:
            d = Path(tmp)
            # skull-stripped FLAIR in its native space, as registration target
            fimg = nib.load(flair_p)
            bmask = np.asanyarray(nib.load(args.masks / f"{sub}_bet.nii.gz").dataobj) > 0
            fdat = np.asanyarray(fimg.dataobj).astype(np.float32) * bmask
            nib.save(nib.Nifti1Image(fdat, fimg.affine), d / "flair_brain.nii.gz")
            run([flirt, "-in", str(t1_p), "-ref", str(d / "flair_brain.nii.gz"), "-dof", "6",
                 "-cost", "normmi", "-out", str(d / "t1.nii.gz")])
            dflair = args.donors / donor / f"{donor}_flair_followup.nii.gz"
            run([flirt, "-in", str(dflair), "-ref", str(d / "flair_brain.nii.gz"), "-dof", "12",
                 "-omat", str(d / "donor.mat"), "-out", str(d / "donor_flair.nii.gz")])
            dseg = args.donors / donor / f"{donor}_seg.nii.gz"
            run([flirt, "-in", str(dseg), "-ref", str(d / "flair_brain.nii.gz"), "-applyxfm",
                 "-init", str(d / "donor.mat"), "-interp", "nearestneighbour",
                 "-out", str(d / "donor_seg.nii.gz")])
            f, affine, spacing = load(flair_p)
            t = load(d / "t1.nii.gz")[0]
            m = load(d / "donor_seg.nii.gz")[0] > 0
            b = load(args.masks / f"{sub}_bet.nii.gz")[0] > 0
            if not np.allclose(spacing, 1.0, atol=1e-3):
                f, affine2, _ = resample(f, affine, spacing, 1.0, 3)
                t = resample(t, affine, spacing, 1.0, 3)[0]
                m = resample(m.astype(np.float32), affine, spacing, 1.0, 1)[0] > 0.5
                b = resample(b.astype(np.float32), affine, spacing, 1.0, 1)[0] > 0.5
                affine = affine2
            f, t = np.clip(f, 0, None) * b, np.clip(t, 0, None) * b
            # white matter from FAST on the registered T1 (brain only)
            nib.save(nib.Nifti1Image(t, affine), d / "t1b.nii.gz")
            run([fast, "-t", "1", "-n", "3", "-g", "-o", str(d / "seg"), str(d / "t1b.nii.gz")])
            wm = np.asanyarray(nib.load(d / "seg_pve_2.nii.gz").dataobj) > 0.5
        lesion = m & wm & b
        lab = components(lesion)
        sizes = np.bincount(lab.ravel())
        lesion = np.isin(lab, np.nonzero(sizes >= args.min_voxels)[0][1:])
        if lesion.sum() < args.min_voxels:
            print(f"{name}: no lesion left inside white matter, skipped", flush=True)
            continue
        stats = []
        ref = []
        for vol in (f, t):
            mean, std = float(vol[b].mean()), float(vol[b].std())
            stats.append({"mean": mean, "std": std})
            ref.append(zscore_with(vol, b, mean, std))
        ref = np.stack(ref)
        dp = load_cached(args.donor_cache, donor, mmap=False)
        dimg = dp.image[[2, 3]].astype(np.float32)  # follow-up FLAIR, T1
        contrast = estimate_contrast(dimg, dp.lesions("followup"), dp.brain)
        step = EvolutionStep(labels=components(lesion), to_lesion=lesion,
                             to_healthy=np.zeros_like(lesion))
        img = render_step(ref, np.zeros(lesion.shape, np.int32), step, b,
                          np.random.default_rng(args.seed + done), contrast=contrast)
        fill = binary_dilation(lesion, STRUCT_26) & b
        meta = {"set": "lemon", "spacing": [1.0, 1.0, 1.0], "available": [True, True],
                "raw": stats, "donor": donor, "donor_contrast": list(contrast),
                "lesion_voxels": int(lesion.sum()), "fill_voxels": int(fill.sum()),
                "affine": np.asarray(affine).tolist()}
        save_case(args.out / name, img, ref, fill, b, meta)
        done += 1
        print(f"{name}: donor {donor}, {int(lab.max())} lesions -> {int(lesion.sum())} vox in "
              f"WM, contrast FLAIR {contrast[0]:+.2f} T1 {contrast[1]:+.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("set", choices=["brainweb", "lemon"])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, nargs="+", default=[1.0, 1.25, 1.5])
    ap.add_argument("--noise", type=float, default=0.03, help="BrainWeb: Rician noise / WM mean")
    ap.add_argument("--margin", type=int, default=0, help="BrainWeb: voxels added to the lesions")
    ap.add_argument("--masks", type=Path, help="LEMON: HD-BET masks (<sub>_bet.nii.gz)")
    ap.add_argument("--donors", type=Path, help="LEMON: raw ImaginEM pairs (lesion donors)")
    ap.add_argument("--donor-cache", type=Path, help="LEMON: ImaginEM cache (splits, contrast)")
    ap.add_argument("--n", type=int, default=15, help="LEMON: number of subjects")
    ap.add_argument("--min-voxels", type=int, default=10, help="LEMON: smallest lesion kept")
    ap.add_argument("--min-donor-voxels", type=int, default=3000,
                    help="LEMON: donors with at least this lesion load (voxels, follow-up)")
    args = ap.parse_args()
    {"brainweb": brainweb, "lemon": lemon}[args.set](args)


if __name__ == "__main__":
    main()
