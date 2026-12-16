"""MSRepaint-style synthesis comparison, native space: lesion dictionary in each healthy subject.

MSRepaint (Sec. 2.8) places the dictionary lesion masks in each healthy subject by deformable
registration. Here the dictionary masks are already in MNI152 1 mm (scripts/msrepaint/msr_mni.py, padded
to GRID); each healthy subject (scripts/msrepaint/msr_mni.py --space native) is registered to the MNI
template once with FSL (flirt 12-dof, then fnirt with the T1_2_MNI152_2mm configuration, on
brain-extracted images), the warp is inverted, and every dictionary mask is warped into the
subject's native grid (nearest neighbour). Output:

    <out>/<subject>/<dictionary scan>_seg.nii.gz      (uint8, the subject's native grid)

which scripts/msrepaint/msr_make_arms.py synth_dict reads with --warped-dictionary.

    uv run python -I scripts/msrepaint/msr_warp_dictionary.py --lemon $MSR/native/lemon \
        --dictionary $MSR/mni/imaginem_train $MSR/mni/mslesseg_train \
        --out $MSR/native/dictionary --spaces 5 --workers 30
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

GRID = (192, 224, 192)


def fsl(cmd: list[str]) -> None:
    env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ"}
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {(r.stderr or r.stdout)[-1500:]}")


def std(name: str) -> Path:
    p = Path(os.environ["FSLDIR"]) / "data" / "standard" / name
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def unpad_to_template(seg_path: Path, out: Path) -> None:
    """Undo msr_mni.pad_to: crop the GRID volume back to the MNI152 1 mm template grid."""
    ref = nib.load(std("MNI152_T1_1mm_brain.nii.gz"))
    v = np.asanyarray(nib.load(seg_path).dataobj)
    lo = [(t - s) // 2 for s, t in zip(ref.shape, GRID, strict=True)]
    crop = v[lo[0]:lo[0] + ref.shape[0], lo[1]:lo[1] + ref.shape[1], lo[2]:lo[2] + ref.shape[2]]
    nib.save(nib.Nifti1Image((crop > 0).astype(np.uint8), ref.affine), out)


def register(subject: Path, work: Path) -> Path:
    """MNI -> subject warp (FSL coordinates of the subject's native T1). Returns its path."""
    inv = work / "mni_to_native_warp.nii.gz"
    if inv.exists():
        return inv
    t1 = subject / f"{subject.name}_t1.nii.gz"
    fsl(["flirt", "-in", str(t1), "-ref", str(std("MNI152_T1_2mm_brain.nii.gz")), "-dof", "12",
         "-omat", str(work / "aff.mat")])
    fsl(["fnirt", f"--in={t1}", f"--aff={work / 'aff.mat'}",
         f"--ref={std('MNI152_T1_2mm_brain.nii.gz')}",
         f"--refmask={std('MNI152_T1_2mm_brain_mask_dil.nii.gz')}",
         "--config=T1_2_MNI152_2mm", f"--cout={work / 'native_to_mni_warp.nii.gz'}"])
    fsl(["invwarp", f"--warp={work / 'native_to_mni_warp.nii.gz'}", f"--ref={t1}",
         f"--out={inv}"])
    return inv


def warp_subject(subject: Path, dictionary: list[Path], out: Path) -> str:
    dst = out / subject.name
    dst.mkdir(parents=True, exist_ok=True)
    inv = register(subject, dst)
    t1 = subject / f"{subject.name}_t1.nii.gz"
    brain = np.asanyarray(nib.load(t1).dataobj) > 0
    done = 0
    with tempfile.TemporaryDirectory() as td:
        for d in dictionary:
            target = dst / f"{d.name}_seg.nii.gz"
            if target.exists():
                continue
            src = Path(td) / f"{d.name}.nii.gz"
            unpad_to_template(d / f"{d.name}_seg.nii.gz", src)
            fsl(["applywarp", f"--in={src}", f"--ref={t1}", f"--warp={inv}",
                 "--interp=nn", f"--out={target}"])
            img = nib.load(target)  # FSL writes float; keep a binary mask in the brain
            m = (np.asanyarray(img.dataobj) > 0.5) & brain
            nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine), target)
            done += 1
    return f"{subject.name}: {done} dictionary masks warped"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lemon", type=Path, required=True, help="msr_mni.py --space native lemon")
    ap.add_argument("--dictionary", type=Path, nargs="+", required=True,
                    help="msr_mni.py (MNI) sets whose masks form the dictionary")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spaces", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    subjects = [args.lemon / n for n in json.loads((args.lemon / "scans.json").read_text())]
    subjects = subjects[: args.spaces]
    dictionary = []
    for root in args.dictionary:
        dictionary += [root / n for n in json.loads((root / "scans.json").read_text())]
    print(f"{len(subjects)} subjects, {len(dictionary)} dictionary masks", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for r in ex.map(warp_subject, subjects, [dictionary] * len(subjects),
                        [args.out] * len(subjects)):
            print(r, flush=True)


if __name__ == "__main__":
    main()
