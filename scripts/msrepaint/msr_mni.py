"""MSRepaint-style synthesis comparison, step 1: every data set in MNI152 1 mm or native space.

--space native (MSRepaint's setting: no registration to a template) keeps each scan in its own
space: skull-stripped, reoriented to the closest RAS orientation (no interpolation), resampled to
1 mm isotropic only when its voxels are not already 1 mm (in its own orientation), cropped to the
brain with a 4-voxel margin and zero-padded to GRID (centre-cropped if the brain is larger).
ISBI 2015 "preprocessed" scans are used as distributed. Lesion dictionaries are then placed in
each healthy subject by deformable registration (scripts/msrepaint/msr_warp_dictionary.py).

--space mni (default):

Each scan is skull-stripped, its T1 registered to FSL's MNI152_T1_1mm_brain (12-dof affine,
`flirt`), and that transform applied to FLAIR and T1 (spline) and to the lesion mask (nearest
neighbour) and brain mask (trilinear > 0.5). Output in the layout of LST-AI's training code
(`training/lst_training/data.py`):

    <out>/<set>/<name>/<name>_flair.nii.gz, <name>_t1.nii.gz, <name>_seg.nii.gz (binary)

The MNI grid (182 x 218 x 182) is zero-padded to GRID = 192 x 224 x 192: LST-AI's network
centre-crops to a shape divisible by 2^5 and refuses smaller volumes, and cropping would cut
brain. Padding only shifts the affine, so the volumes stay in MNI space.

Sets (docs/design_msrepaint_synthesis.md):
    isbi            ISBI 2015 training, 21 sessions, preprocessed (already MNI-like), rater-1 mask:
                    the real base set (arm 1) and the CarveMix / synthSEL bases (arms 2-3)
    mslesseg_train  MSLesSeg train: lesion masks for the lesion dictionary (arm 4)
    mslesseg_test   MSLesSeg test (22): test set
    openms          Open MS cross-sectional (30; = UMCL in MSRepaint): test set
    imaginem_train  ImaginEM training pairs, follow-up, seg > 0: lesion dictionary (arm 4)
    imaginem_test   ImaginEM test pairs, follow-up, seg > 0 (77): test set
    lemon           healthy LEMON subjects (FLAIR + MP2RAGE T1, HD-BET mask): healthy anatomy
                    for the lesion dictionary (arm 4); T1 is first registered to FLAIR (6 dof)

    uv run python -I scripts/msrepaint/msr_mni.py isbi --raw $LUSTRE/isbi2015/raw/training \
        --out $LUSTRE/msr/mni
    (see slurm/20_msr_prepare.sbatch for every set)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

GRID = (192, 224, 192)


def pad_to(vol: np.ndarray, affine: np.ndarray, shape=GRID) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad `vol` symmetrically to `shape`; the affine keeps world coordinates."""
    lo = [(t - s) // 2 for s, t in zip(vol.shape, shape, strict=True)]
    if min(lo) < 0:
        raise ValueError(f"{vol.shape} is larger than {shape}")
    out = np.pad(vol, [(a, t - s - a) for a, s, t in zip(lo, vol.shape, shape, strict=True)])
    shift = np.eye(4)
    shift[:3, 3] = -np.asarray(lo, float)
    return out, affine @ shift


def fit_grid(vol: np.ndarray, affine: np.ndarray, brain: np.ndarray, shape=GRID,
             margin: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Crop `vol` to the bounding box of `brain` (+ margin), centre-crop any axis still larger than
    `shape`, then zero-pad to `shape`. The affine keeps world coordinates."""
    idx = np.argwhere(brain)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, brain.shape)
    for a in range(3):
        if hi[a] - lo[a] > shape[a]:
            c = (lo[a] + hi[a]) // 2
            lo[a], hi[a] = c - shape[a] // 2, c - shape[a] // 2 + shape[a]
    crop = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    shift = np.eye(4)
    shift[:3, 3] = lo
    return pad_to(crop, affine @ shift, shape)


def to_native(name: str, flair: Path, t1: Path, brain: Path | None, seg: Path | None, out: Path,
              t1_other_grid: bool = False, min_lesion_label: int = 1) -> str:
    """One scan in its own space (see the module docstring), LST-AI layout. Returns a status."""
    from nibabel.processing import resample_to_output

    dst = out / name
    if (dst / f"{name}_flair.nii.gz").exists():
        return f"{name}: done before"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if t1_other_grid:  # LEMON: MP2RAGE T1 on its own grid -> FLAIR grid (rigid)
            fsl(["flirt", "-in", str(t1), "-ref", str(flair), "-dof", "6", "-cost", "mutualinfo",
                 "-interp", "spline", "-out", str(tmp / "t1_on_flair.nii.gz")])
            t1 = tmp / "t1_on_flair.nii.gz"
        fimg = nib.load(flair)
        f = np.asanyarray(fimg.dataobj).astype(np.float32)
        t = np.asanyarray(nib.load(t1).dataobj).astype(np.float32)
        if t.shape != f.shape:
            raise ValueError(f"{name}: FLAIR {f.shape} and T1 {t.shape} differ")
        b = (np.asanyarray(nib.load(brain).dataobj) > 0) if brain else (f != 0) | (t != 0)
        s = (np.asanyarray(nib.load(seg).dataobj) >= min_lesion_label) & b \
            if seg is not None else np.zeros(b.shape, bool)
        aff = fimg.affine
        vols = {"flair": np.where(b, np.clip(f, 0, None), 0),
                "t1": np.where(b, np.clip(t, 0, None), 0),
                "brain": b.astype(np.float32), "seg": s.astype(np.float32)}
        imgs = {k: nib.as_closest_canonical(nib.Nifti1Image(v.astype(np.float32), aff))
                for k, v in vols.items()}
        zooms = np.asarray(imgs["flair"].header.get_zooms()[:3], float)
        resampled = bool(np.any(np.abs(zooms - 1.0) > 0.05))
        if resampled:
            order = {"flair": 3, "t1": 3, "brain": 1, "seg": 1}
            imgs = {k: resample_to_output(v, (1.0, 1.0, 1.0), order=order[k])
                    for k, v in imgs.items()}
        bm = np.asanyarray(imgs["brain"].dataobj) > 0.5
        caff = imgs["brain"].affine
        dst.mkdir(parents=True, exist_ok=True)
        for key in ("flair", "t1"):
            v = np.where(bm, np.clip(np.asanyarray(imgs[key].dataobj), 0, None), 0)
            v, aff_p = fit_grid(v.astype(np.float32), caff, bm)
            nib.save(nib.Nifti1Image(v, aff_p), dst / f"{name}_{key}.nii.gz")
        sm = (np.asanyarray(imgs["seg"].dataobj) > 0.5) & bm
        sm, aff_p = fit_grid(sm.astype(np.uint8), caff, bm)
        nib.save(nib.Nifti1Image(sm, aff_p), dst / f"{name}_seg.nii.gz")
    return (f"{name}: {int(sm.sum())} lesion voxels, native voxels "
            f"{'x'.join(f'{z:.2f}' for z in zooms)}{' -> 1 mm' if resampled else ''}")


def fsl(cmd: list[str]) -> None:
    env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ"}
    subprocess.run(cmd, check=True, env=env, capture_output=True)


def template() -> Path:
    t = Path(os.environ["FSLDIR"]) / "data" / "standard" / "MNI152_T1_1mm_brain.nii.gz"
    if not t.exists():
        raise FileNotFoundError(f"{t} (install fsl-data_standard)")
    return t


def to_mni(name: str, flair: Path, t1: Path, brain: Path | None, seg: Path | None, out: Path,
           t1_other_grid: bool = False, min_lesion_label: int = 1) -> str:
    """Register one scan to MNI and write it in the LST-AI layout. Returns a status line."""
    dst = out / name
    if (dst / f"{name}_flair.nii.gz").exists():
        return f"{name}: done before"
    ref = template()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fimg = nib.load(flair)
        f = np.asanyarray(fimg.dataobj).astype(np.float32)
        if t1_other_grid:  # LEMON: MP2RAGE T1 on its own grid -> FLAIR grid (rigid)
            fsl(["flirt", "-in", str(t1), "-ref", str(flair), "-dof", "6", "-cost", "mutualinfo",
                 "-interp", "spline", "-out", str(tmp / "t1_on_flair.nii.gz")])
            t1 = tmp / "t1_on_flair.nii.gz"
        t = np.asanyarray(nib.load(t1).dataobj).astype(np.float32)
        if t.shape != f.shape:
            raise ValueError(f"{name}: FLAIR {f.shape} and T1 {t.shape} differ")
        b = (np.asanyarray(nib.load(brain).dataobj) > 0) if brain else (f != 0) | (t != 0)
        aff = fimg.affine
        for key, vol in (("flair", f), ("t1", t)):
            nib.save(nib.Nifti1Image(np.where(b, np.clip(vol, 0, None), 0).astype(np.float32),
                                     aff), tmp / f"{key}.nii.gz")
        nib.save(nib.Nifti1Image(b.astype(np.float32), aff), tmp / "brain.nii.gz")
        if seg is not None:
            s = np.asanyarray(nib.load(seg).dataobj)
            nib.save(nib.Nifti1Image(((s >= min_lesion_label) & b).astype(np.float32), aff),
                     tmp / "seg.nii.gz")
        fsl(["flirt", "-in", str(tmp / "t1.nii.gz"), "-ref", str(ref), "-dof", "12",
             "-omat", str(tmp / "to_mni.mat")])
        app = ["-ref", str(ref), "-applyxfm", "-init", str(tmp / "to_mni.mat")]
        for key, interp in (("flair", "spline"), ("t1", "spline"), ("brain", "trilinear"),
                            ("seg", "nearestneighbour")):
            if (tmp / f"{key}.nii.gz").exists():
                fsl(["flirt", "-in", str(tmp / f"{key}.nii.gz"), *app, "-interp", interp,
                     "-out", str(tmp / f"{key}_mni.nii.gz")])
        rimg = nib.load(tmp / "brain_mni.nii.gz")
        bm = np.asanyarray(rimg.dataobj) > 0.5
        dst.mkdir(parents=True, exist_ok=True)
        for key in ("flair", "t1"):
            v = np.asanyarray(nib.load(tmp / f"{key}_mni.nii.gz").dataobj).astype(np.float32)
            v, aff_p = pad_to(np.where(bm, np.clip(v, 0, None), 0).astype(np.float32),
                              rimg.affine)
            nib.save(nib.Nifti1Image(v, aff_p), dst / f"{name}_{key}.nii.gz")
        s = (np.asanyarray(nib.load(tmp / "seg_mni.nii.gz").dataobj) > 0.5) & bm \
            if seg is not None else np.zeros(bm.shape, bool)
        s, aff_p = pad_to(s.astype(np.uint8), rimg.affine)
        nib.save(nib.Nifti1Image(s, aff_p), dst / f"{name}_seg.nii.gz")
        shutil.copy(tmp / "to_mni.mat", dst / f"{name}_to_mni.mat")
    return f"{name}: {int(s.sum())} lesion voxels in MNI"


# --- the scans of each set: (name, flair, t1, brain, seg, t1_other_grid, min_lesion_label) ----
def scans(args: argparse.Namespace) -> list[tuple]:
    r, s = args.raw, args.set
    if s == "isbi":
        out = []
        for flair in sorted(r.glob("training0*/preprocessed/*_flair_pp.nii")):
            stem = flair.name.replace("_flair_pp.nii", "")  # training01_01
            out.append((f"ISBI_{stem.replace('training', '')}", flair,
                        flair.with_name(f"{stem}_mprage_pp.nii"), None,
                        flair.parents[1] / "masks" / f"{stem}_mask{args.rater}.nii", False, 1))
        return out
    if s.startswith("mslesseg"):
        split = s.split("_")[1]
        out = []
        for d in sorted((r / split).rglob("*_FLAIR.nii.gz")):
            stem = d.name.replace("_FLAIR.nii.gz", "")
            out.append((f"MSL_{stem}", d, d.with_name(f"{stem}_T1.nii.gz"), None,
                        d.with_name(f"{stem}_MASK.nii.gz"), False, 1))
        return out
    if s == "openms":
        return [(f"OMSX_{p.name}", p / "FLAIR.nii.gz", p / "T1W.nii.gz", p / "brainmask.nii.gz",
                 p / "consensus_gt.nii.gz", False, 1) for p in sorted(r.glob("patient*"))]
    if s.startswith("imaginem"):
        split = s.split("_")[1]
        pairs = json.loads(args.splits.read_text())[split]
        return [(p, r / p / f"{p}_flair_followup.nii.gz", r / p / f"{p}_t1_followup.nii.gz",
                 None, r / p / f"{p}_seg.nii.gz", False, 1) for p in pairs]
    if s == "lemon":
        ids = args.subjects.read_text().split()[: args.limit or None]
        out = []
        for i in ids:
            sub = "sub-" + i.removeprefix("LEMON_").removeprefix("sub-")
            a = r / sub / "ses-01" / "anat"
            out.append((f"LEMON_{sub[4:]}", a / f"{sub}_ses-01_acq-highres_FLAIR.nii.gz",
                        a / f"{sub}_ses-01_acq-mp2rage_T1w.nii.gz",
                        args.masks / f"{sub}_bet.nii.gz", None, True, 1))
        return out
    raise ValueError(s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("set", choices=["isbi", "mslesseg_train", "mslesseg_test", "openms",
                                    "imaginem_train", "imaginem_test", "lemon"])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="root; the set is a subfolder")
    ap.add_argument("--rater", type=int, default=1, help="isbi: mask of rater 1 or 2")
    ap.add_argument("--splits", type=Path, help="imaginem: splits.json of the cache")
    ap.add_argument("--subjects", type=Path, help="lemon: subject ids, one per line")
    ap.add_argument("--masks", type=Path, help="lemon: HD-BET masks <sub>_bet.nii.gz")
    ap.add_argument("--limit", type=int, default=0, help="lemon: first N subjects")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--space", choices=["mni", "native"], default="mni")
    args = ap.parse_args()
    out = args.out / args.set
    out.mkdir(parents=True, exist_ok=True)
    todo = [x for x in scans(args) if all(p is None or Path(p).exists() for p in x[1:5])]
    missing = len(scans(args)) - len(todo)
    print(f"{args.set}: {len(todo)} scans ({missing} skipped for missing files)", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        fn = to_native if args.space == "native" else to_mni
        futs = [ex.submit(fn, n, f, t, b, s, out, other, lab)
                for n, f, t, b, s, other, lab in todo]
        for fu in futs:
            print(fu.result(), flush=True)
    names = sorted(p.name for p in out.iterdir() if (p / f"{p.name}_flair.nii.gz").exists())
    (out / "scans.json").write_text(json.dumps(names, indent=1))
    print(f"{args.set}: {len(names)} scans in {out}")


if __name__ == "__main__":
    main()
