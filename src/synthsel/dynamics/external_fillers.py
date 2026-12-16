"""Original implementations of two published T1w lesion fillers, run as external programs.

Used only as baselines for lesion filling (`scripts/evaluation/evaluate_filling.py`);
nothing here re-implements the methods. NiftySeg's `seg_FillLesions` is wrapped in
`synthsel.dynamics.published.niftyseg_fill`.

- **FSL lesion filling** (Battaglini et al., 2012): FSL's `lesion_filling`, with the white-matter
  mask from FSL's `fast` (partial-volume estimate of white matter above 0.5) as the method's
  documentation prescribes, plus the lesion voxels; relaxed to > 0.1 when lesion_filling refuses
  a lesion with no white matter on its border. T1w only. Installed with `scripts/data/setup_external_fillers.sh`
  (FSL's own conda packages `fsl-lesions`, `fsl-fast4`), found in `$FSL_BIN`, `PATH` or
  `~/opt/fsl/bin`.
- **FastSurfer-LIT** (Pollak et al., 2025): the `lit-inpainting` command of the `neurolit` package
  with its released weights and default settings (50 DDIM steps with RePaint 10/15, the
  recommended fast preset); `slow=True` selects the original 1000-step DDPM. T1w only. Found in
  `$LIT_BIN`, `PATH` or `~/opt/lit-venv/bin`. About 17 min per volume on a GPU (5.5 h on CPU).

Both take a whole-brain T1w volume and a binary mask of the voxels to fill, and change only those
voxels in the returned image (the rest is copied back, so geometry and intensities outside the
mask are exactly the input's).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np


def _find(name: str, env: str, fallback: Path) -> str:
    """Executable `name`: $<env> (file or folder), PATH, or the fallback folder."""
    cands = [os.environ.get(env, ""), shutil.which(name) or "", str(fallback)]
    for c in cands:
        if not c:
            continue
        p = Path(c)
        exe = p if p.is_file() else p / name
        if exe.is_file() and os.access(exe, os.X_OK):
            return str(exe)
    raise FileNotFoundError(f"{name} not found: run scripts/data/setup_external_fillers.sh or set ${env}")


def find_fsl(name: str) -> str:
    return _find(name, "FSL_BIN", Path.home() / "opt/fsl/bin")


def fsl_env(exe: str) -> dict[str, str]:
    """Environment for an FSL program: FSLDIR (the prefix of its bin/) and NIfTI-gz output,
    which FSL's tools require and which a conda install does not set."""
    env = dict(os.environ)
    env.setdefault("FSLDIR", str(Path(exe).resolve().parent.parent))
    env.setdefault("FSLOUTPUTTYPE", "NIFTI_GZ")
    return env


def _run(cmd: list[str], **kw) -> None:
    """Run an external tool; on failure raise with its own error message."""
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({r.returncode}): "
                           f"{(r.stderr or r.stdout).strip()[-2000:]}")


def find_lit() -> str:
    return _find("lit-inpainting", "LIT_BIN", Path.home() / "opt/lit-venv/bin")


def _positive(t1: np.ndarray, brain: np.ndarray) -> tuple[np.ndarray, float, float]:
    """z-scored T1 -> positive intensities (background 0), as FSL's tools expect a skull-stripped
    T1 with a zero background. Returns the image and the (scale, offset) to undo it."""
    lo = float(t1[brain].min())
    scale = 100.0
    out = np.zeros_like(t1, dtype=np.float32)
    out[brain] = (t1[brain] - lo) * scale + 100.0
    return out, scale, lo


def fsl_fill(t1: np.ndarray, fill: np.ndarray, brain: np.ndarray,
             spacing: tuple[float, ...]) -> np.ndarray:
    """FSL lesion filling of the `fill` voxels of a T1w volume (X, Y, Z)."""
    lesion_filling, fast = find_fsl("lesion_filling"), find_fsl("fast")
    out = t1.copy()
    if not fill.any():
        return out
    affine = np.diag([*spacing, 1.0])
    pos, scale, lo = _positive(t1, brain)
    with tempfile.TemporaryDirectory(prefix="fslfill_") as tmp:
        d = Path(tmp)
        nib.save(nib.Nifti1Image(pos, affine), d / "t1.nii.gz")
        # FAST segments the T1 with the lesion voxels still in it, as in the method's use
        _run([fast, "-t", "1", "-n", "3", "-g", "-o", str(d / "seg"), str(d / "t1.nii.gz")],
             env=fsl_env(fast))
        pve = np.asanyarray(nib.load(d / "seg_pve_2.nii.gz").dataobj)
        nib.save(nib.Nifti1Image(fill.astype(np.uint8), affine), d / "lesion.nii.gz")
        # lesion_filling samples white matter on each lesion's outer border and refuses a lesion
        # with none there; FAST labels dark T1 lesions and their partial-volume rim as grey
        # matter or CSF. White matter = partial volume > 0.5 plus the lesions; if FSL still
        # refuses (a lesion bordered only by partial-volume voxels), > 0.1 plus the lesions.
        for thr in (0.5, 0.1):
            wm = (pve > thr) | fill
            nib.save(nib.Nifti1Image(wm.astype(np.uint8), affine), d / "wm.nii.gz")
            try:
                _run([lesion_filling, "-i", str(d / "t1.nii.gz"), "-l", str(d / "lesion.nii.gz"),
                      "-w", str(d / "wm.nii.gz"), "-o", str(d / "filled.nii.gz")],
                     env=fsl_env(lesion_filling))
                break
            except RuntimeError:
                if thr == 0.1:
                    raise
                print("FSL lesion_filling: white-matter mask relaxed to partial volume > 0.1",
                      flush=True)
        filled = np.asanyarray(nib.load(d / "filled.nii.gz").dataobj).astype(np.float32)
    out[fill] = (filled[fill] - 100.0) / scale + lo
    return out


def lit_fill(t1: np.ndarray, fill: np.ndarray, brain: np.ndarray, spacing: tuple[float, ...],
             dilate: int = 0, slow: bool = False, extra: tuple[str, ...] = ()) -> np.ndarray:
    """FastSurfer-LIT inpainting of the `fill` voxels of a T1w volume (X, Y, Z).

    The z-scored T1 is shifted to positive intensities with a zero background first (as for
    FSL), because LIT conforms the image with its own intensity rescaling, which assumes a
    non-negative MR magnitude image."""
    exe = find_lit()
    out = t1.copy()
    if not fill.any():
        return out
    affine = np.diag([*spacing, 1.0])
    pos, scale, lo = _positive(t1, brain)
    with tempfile.TemporaryDirectory(prefix="litfill_") as tmp:
        d = Path(tmp)
        nib.save(nib.Nifti1Image(pos, affine), d / "t1.nii.gz")
        nib.save(nib.Nifti1Image(fill.astype(np.uint8), affine), d / "mask.nii.gz")
        cmd = [exe, "--input_image", str(d / "t1.nii.gz"), "--lesion_mask", str(d / "mask.nii.gz"),
               "--output_directory", str(d / "lit"), "--keepgeom", "--dilate", str(dilate), *extra]
        if slow:
            cmd.append("--slow")
        subprocess.run(cmd, check=True, capture_output=True)
        res = d / "lit" / "inpainting_volumes" / "inpainting_result.nii.gz"
        filled = np.asanyarray(nib.load(res).dataobj).astype(np.float32)
    if filled.shape != t1.shape:
        raise RuntimeError(f"LIT output shape {filled.shape} differs from the input {t1.shape}")
    # LIT may return its conformed intensity scale: map it back with a linear fit on the brain
    # voxels it was not asked to change (identity if LIT kept the input scale)
    keep = brain & ~fill
    a, b = np.polyfit(filled[keep].astype(np.float64), pos[keep].astype(np.float64), 1)
    out[fill] = (a * filled[fill] + b - 100.0) / scale + lo
    return out
