"""Lesion masks composed from a dictionary of real lesion masks (MSRepaint, Sec. 2.8.2).

Used to make the synthetic lesion masks of the MSRepaint-style synthesis comparison
(scripts/msrepaint/msr_make_arms.py). The dictionary scans must be on the target's grid.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import label

from synthsel.synthesis.copy_paste import STRUCT_26

CSF_Z, MAX_CSF, MIN_IN_BRAIN = -1.0, 0.25, 0.95  # dictionary lesion placement checks


def composite_mask(dictionary: list[Path], brain: np.ndarray, flair_z: np.ndarray,
                   rng: np.random.Generator, n_scans: int = 8) -> np.ndarray:
    """MSRepaint Sec. 2.8.2: 1/8 of the lesions of each of 8 random dictionary scans, kept only
    if (almost) all inside the brain and not mostly in CSF of the target."""
    out = np.zeros(brain.shape, bool)
    for i in rng.choice(len(dictionary), size=min(n_scans, len(dictionary)), replace=False):
        d = dictionary[i]
        path = d if d.is_file() else d / f"{d.name}_seg.nii.gz"
        seg = np.asanyarray(nib.load(path).dataobj) > 0
        lab, n = label(seg, structure=STRUCT_26)
        if n == 0:
            continue
        take = rng.choice(np.arange(1, n + 1), size=max(1, round(n / n_scans)), replace=False)
        for lid in take:
            comp = lab == lid
            vox = comp.sum()
            if (comp & brain).sum() < MIN_IN_BRAIN * vox:
                continue
            if ((flair_z < CSF_Z) & comp).sum() > MAX_CSF * vox:
                continue
            out |= comp & brain
    return out
