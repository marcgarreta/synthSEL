"""Rendering of mask changes with published methods (the literature baseline).

- **New lesions: CarveMix** (Zhang X. et al., MICCAI 2021). The new lesion's shape comes from a
  real donor lesion (`LesionBank`), and its intensities are carved from the donor with a margin
  and blended into the recipient after a local intensity match (`synthesis.copy_paste.paste`).
- **Shrinkage: patch-based lesion filling** (Prados et al., NeuroImage 2016), with NiftySeg's
  `seg_FillLesions`: each removed voxel is filled from the most similar lesion-free patch.
  Other lesions are excluded from the search area, so they are never copied into the fill.
- **Growth: no published method edits part of an existing lesion**; copy-paste cannot (Garreta,
  2026, M2 p. 18). Growth is therefore rendered with the heuristic renderer and flagged, which
  is exactly the gap the diffusion model addresses.

Everything outside the changed voxels (and the CarveMix blending margin) is unchanged.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from synthsel.dynamics.bank import BankLesion
from synthsel.dynamics.evolution import EvolutionStep
from synthsel.dynamics.render import render_step
from synthsel.synthesis.copy_paste import carve_weight, paste


def find_fill_lesions() -> str:
    """Path of NiftySeg's `seg_FillLesions`: $NIFTYSEG_BIN, PATH, or ~/opt/niftyseg/bin."""
    candidates = [os.environ.get("NIFTYSEG_BIN", ""), shutil.which("seg_FillLesions") or "",
                  str(Path.home() / "opt/niftyseg/bin")]
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        exe = p if p.is_file() else p / "seg_FillLesions"
        if exe.is_file() and os.access(exe, os.X_OK):
            return str(exe)
    raise FileNotFoundError("seg_FillLesions not found: build NiftySeg or set NIFTYSEG_BIN")


def niftyseg_fill(image: np.ndarray, fill: np.ndarray, search: np.ndarray,
                  spacing: tuple[float, ...], exe: str | None = None) -> np.ndarray:
    """Fill `fill` voxels of each channel of `image` (C, X, Y, Z) with Prados et al. (2016).

    `search` restricts where donor patches may come from (lesion-free brain). Only voxels in
    `fill` are changed in the returned image.
    """
    exe = exe or find_fill_lesions()
    out = image.copy()
    if not fill.any():
        return out
    affine = np.diag([*spacing, 1.0])
    with tempfile.TemporaryDirectory(prefix="segfill_") as tmp:
        t = Path(tmp)
        nib.save(nib.Nifti1Image(fill.astype(np.uint8), affine), t / "fill.nii.gz")
        nib.save(nib.Nifti1Image(search.astype(np.uint8), affine), t / "search.nii.gz")
        for c in range(image.shape[0]):
            nib.save(nib.Nifti1Image(image[c].astype(np.float32), affine), t / "in.nii.gz")
            subprocess.run([exe, "-i", str(t / "in.nii.gz"), "-l", str(t / "fill.nii.gz"),
                            "-mask", str(t / "search.nii.gz"), "-o", str(t / "out.nii.gz")],
                           check=True, capture_output=True)
            filled = np.asanyarray(nib.load(t / "out.nii.gz").dataobj).astype(np.float32)
            out[c][fill] = filled[fill]
    return out


def carvemix_new(image: np.ndarray, sl: tuple[slice, ...], item: BankLesion,
                 brain: np.ndarray, spacing: tuple[float, ...], margin_mm: float = 2.0
                 ) -> np.ndarray:
    """Paste a donor lesion (CarveMix) at the placement `sl`, channel by channel."""
    out = image.copy()
    lesion = item.mask
    weight = carve_weight(lesion, margin_mm, spacing)
    weight *= brain[sl]  # never paste outside the brain
    for c in range(image.shape[0]):
        local, _ = paste(out[c][sl], item.image[c], lesion, weight)
        out[c][sl] = local
    return out


def render_step_published(image: np.ndarray, before: np.ndarray, step: EvolutionStep,
                          brain: np.ndarray, spacing: tuple[float, ...],
                          rng: np.random.Generator, exe: str | None = None,
                          **heuristic_kw) -> np.ndarray:
    """CarveMix for new lesions, NiftySeg filling for shrinkage, heuristic for growth."""
    new_ids = {c.lesion for c in step.changes if c.kind == "new"}
    grow_ids = {c.lesion for c in step.changes if c.kind == "grow"}
    # 1. growth (no published method): heuristic on the grown rims only
    grow_step = EvolutionStep(step.labels, step.to_lesion & np.isin(step.labels, list(grow_ids)),
                              np.zeros_like(step.to_healthy), step.changes)
    out = render_step(image, before, grow_step, brain, rng, **heuristic_kw)
    # 2. shrinkage: patch-based filling from lesion-free brain
    search = brain & (step.labels == 0) & (before == 0)
    out = niftyseg_fill(out, step.to_healthy & brain, search, spacing, exe)
    # 3. new lesions: CarveMix from the donor of each shape
    for lid in new_ids:
        if lid in step.sources:
            sl, item = step.sources[lid]
            out = carvemix_new(out, sl, item, brain, spacing)
        else:  # no donor (random blob): heuristic
            only = EvolutionStep(step.labels, step.to_lesion & (step.labels == lid),
                                 np.zeros_like(step.to_healthy), step.changes)
            out = render_step(out, before, only, brain, rng, **heuristic_kw)
    out[:, ~brain] = 0
    return out
