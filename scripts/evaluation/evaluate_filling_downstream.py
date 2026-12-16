"""What filling does to two later analyses: tissue segmentation and the Jacobian between visits.

The two checks that lesion-filling papers use besides the error inside the filled voxels
(Durrer et al. 2024, Pollak et al. 2025, Zhang J. et al. 2025, Karimaghaloo et al. 2026). They
use the filled volumes saved by `scripts/evaluation/evaluate_filling.py --save-volumes`: ImaginEM test
pairs whose new lesions are filled in the follow-up, with the baseline T1 of the same patient as
the lesion-free reference (the same design as the filling test).

    tissue    FSL FAST (CSF, grey matter, white matter) on the filled T1 and on the reference T1.
              Dice of each tissue between the two segmentations, inside the filled voxels plus a
              10-voxel border (the only place where filling can change the segmentation).
    jacobian  diffeomorphic demons registers the baseline T1 (fixed) to the filled follow-up T1
              (moving) in a crop around each of the largest filled lesions. The filled region
              should look like the baseline tissue, so the log-Jacobian determinant should stay
              close to 0 (no volume change). Mean |log J| inside the filled voxels and in two rings
              around them (1-3 and 4-6 voxels), as the rings of Karimaghaloo et al. A filler that
              leaves an artificial lesion or an artificial hole gives a larger deformation.

    uv run --extra dl python -I scripts/evaluation/evaluate_filling_downstream.py \
        --volumes $LUSTRE/filling_vol/imaginem --out results/filling_downstream/imaginem

Writes <out>/tissue.csv, <out>/jacobian.csv and <out>/summary.json.
"""

import argparse
import csv
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, label

from synthsel.dynamics.external_fillers import _positive, _run, find_fsl, fsl_env
from synthsel.dynamics.render import ring
from synthsel.synthesis.copy_paste import STRUCT_26

METHODS = ("unfilled", "fsl", "niftyseg", "lit", "synthsel", "synthsel_t1")
TISSUES = {1: "csf", 2: "gm", 3: "wm"}


def fast_labels(t1: np.ndarray, brain: np.ndarray, spacing) -> np.ndarray:
    """FAST tissue labels (1 CSF, 2 GM, 3 WM) of a z-scored T1 volume."""
    fast = find_fsl("fast")
    pos, _, _ = _positive(t1.astype(np.float32), brain)
    with tempfile.TemporaryDirectory(prefix="fastds_") as tmp:
        d = Path(tmp)
        nib.save(nib.Nifti1Image(pos, np.diag([*spacing, 1.0])), d / "t1.nii.gz")
        _run([fast, "-t", "1", "-n", "3", "-o", str(d / "seg"), str(d / "t1.nii.gz")],
             env=fsl_env(fast))
        return np.asanyarray(nib.load(d / "seg_seg.nii.gz").dataobj).astype(np.uint8)


def log_jacobian(fixed: np.ndarray, moving: np.ndarray, spacing, iterations: int = 60,
                 smoothing: float = 1.5) -> np.ndarray:
    """log of the Jacobian determinant of the demons field that registers moving to fixed."""
    import SimpleITK as sitk

    def img(a: np.ndarray) -> "sitk.Image":
        im = sitk.GetImageFromArray(np.ascontiguousarray(a.transpose(2, 1, 0), np.float32))
        im.SetSpacing(tuple(float(s) for s in spacing))
        return im

    demons = sitk.DiffeomorphicDemonsRegistrationFilter()
    demons.SetNumberOfIterations(iterations)
    demons.SetStandardDeviations(smoothing)
    field = demons.Execute(img(fixed), img(moving))
    jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
    return np.log(np.clip(jac.transpose(2, 1, 0), 0.1, 10.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--volumes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--workers", type=int, default=8, help="FAST runs in parallel")
    ap.add_argument("--lesions", type=int, default=3, help="largest filled lesions per case")
    ap.add_argument("--min-voxels", type=int, default=30)
    ap.add_argument("--margin", type=int, default=16, help="crop margin around a lesion")
    ap.add_argument("--border", type=int, default=10, help="border of the segmentation region")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = sorted(d for d in args.volumes.iterdir() if (d / "case.npz").exists())
    tissue_rows, jac_rows = [], []
    for cd in cases:
        c = np.load(cd / "case.npz")
        ref_t1 = c["reference"][1].astype(np.float32)
        fill, brain, other = c["fill"], c["brain"], c["other"]
        spacing = tuple(float(s) for s in c["spacing"])
        methods = [m for m in args.methods if (cd / f"{m}.npz").exists()]
        outs = {m: np.load(cd / f"{m}.npz")["out"][1].astype(np.float32) for m in methods}

        # ---- tissue segmentation: reference and every method, FAST in parallel
        jobs = {"reference": ref_t1, **outs}
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {k: ex.submit(fast_labels, v, brain, spacing) for k, v in jobs.items()}
            seg = {k: f.result() for k, f in futs.items()}
        roi = binary_dilation(fill, STRUCT_26, iterations=args.border) & brain
        for m in methods:
            for k, name in TISSUES.items():
                a, b = seg[m][roi] == k, seg["reference"][roi] == k
                den = a.sum() + b.sum()
                tissue_rows.append({"case": cd.name, "method": m, "tissue": name,
                                    "voxels": int(roi.sum()),
                                    "dice": float(2 * (a & b).sum() / den) if den else np.nan})

        # ---- Jacobian between baseline and filled follow-up, around the largest lesions
        lab, n = label(fill, structure=STRUCT_26)
        sizes = np.bincount(lab.ravel())[1:]
        for li in np.argsort(sizes)[::-1][:args.lesions]:
            if sizes[li] < args.min_voxels:
                continue
            les = lab == (li + 1)
            idx = np.argwhere(les)
            lo = np.maximum(idx.min(0) - args.margin, 0)
            hi = np.minimum(idx.max(0) + args.margin + 1, les.shape)
            sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
            les_c = les[sl]
            zones = {"lesion": les_c,
                     "ring_1_3": ring(les, 1, 3)[sl] & brain[sl] & ~other[sl] & ~fill[sl],
                     "ring_4_6": ring(les, 4, 6)[sl] & brain[sl] & ~other[sl] & ~fill[sl]}
            for m in methods:
                lj = log_jacobian(ref_t1[sl], outs[m][sl], spacing)
                for zname, z in zones.items():
                    if z.any():
                        jac_rows.append({"case": cd.name, "method": m, "lesion": int(li + 1),
                                         "voxels": int(les.sum()), "region": zname,
                                         "abs_log_j": float(np.abs(lj[z]).mean())})
        print(cd.name, "done", flush=True)
        for name, rows in (("tissue", tissue_rows), ("jacobian", jac_rows)):
            if rows:
                with open(args.out / f"{name}.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)

    summary = {"tissue": {}, "jacobian": {}}
    for m in args.methods:
        for t in TISSUES.values():
            v = [r["dice"] for r in tissue_rows if r["method"] == m and r["tissue"] == t]
            if v:
                summary["tissue"].setdefault(m, {})[t] = {"median": float(np.nanmedian(v)),
                                                           "mean": float(np.nanmean(v)),
                                                           "n": len(v)}
        for z in ("lesion", "ring_1_3", "ring_4_6"):
            v = [r["abs_log_j"] for r in jac_rows if r["method"] == m and r["region"] == z]
            if v:
                summary["jacobian"].setdefault(m, {})[z] = {"median": float(np.median(v)),
                                                            "mean": float(np.mean(v)),
                                                            "n": len(v)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
