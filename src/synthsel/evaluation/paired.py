"""Paired realism: render a *real* change and compare it with the *real* follow-up.

The simulator's masks are not predictions of where a lesion will change, so a synthetic
follow-up cannot be compared voxel-wise with a real one when the masks come from the simulator.
Here the mask comes from the real follow-up instead (ImaginEM new lesions; Open MS longitudinal
change mask), so the renderer is the only thing under test, and the real follow-up is the truth.

Per changed region and channel:

- `mae`: |synthetic - real follow-up| inside the region (z-score units);
- `mae_unchanged`: the same for the baseline copied unchanged (the error of rendering nothing);
- `mae_floor`: |baseline - real follow-up| in a healthy ring around the region, i.e. how much two
  real scans differ where nothing changed (no renderer can be expected to beat it);
- `contrast_*`: region mean minus the median of that ring, for the real and synthetic follow-up
  (self-referenced, so robust to global intensity differences between the two real scans);
- `std_*`: intensity spread inside the region (texture).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

from synthsel.synthesis.copy_paste import STRUCT_26


def ring(region: np.ndarray, inner: int = 1, outer: int = 3) -> np.ndarray:
    """Voxels between the `inner` and `outer` 26-dilations of `region`."""
    a = binary_dilation(region, STRUCT_26, iterations=inner)
    b = binary_dilation(region, STRUCT_26, iterations=outer)
    return b & ~a


def paired_metrics(synth: np.ndarray, real: np.ndarray, base: np.ndarray, region: np.ndarray,
                   valid: np.ndarray, exclude: np.ndarray | None = None) -> dict[str, float]:
    """Metrics of one region in one channel (3D arrays, z-scored). See the module docstring.

    `valid` marks voxels where all three images are defined (inside the brain at both time
    points); `exclude` marks voxels that must not be used as healthy reference (other lesions,
    other changes).
    """
    region = region & valid
    if not region.any():
        raise ValueError("empty region")
    bg = ring(region) & valid
    if exclude is not None:
        bg &= ~exclude
    if bg.sum() < 5:  # crowded: fall back to a wider ring
        bg = ring(region, 1, 6) & valid & (~exclude if exclude is not None else True)
    ref_real = float(np.median(real[bg])) if bg.any() else float("nan")
    ref_synth = float(np.median(synth[bg])) if bg.any() else float("nan")
    c_real = float(real[region].mean()) - ref_real
    c_synth = float(synth[region].mean()) - ref_synth
    return {
        "voxels": float(region.sum()),
        "mae": float(np.abs(synth[region] - real[region]).mean()),
        "mae_unchanged": float(np.abs(base[region] - real[region]).mean()),
        "mae_floor": float(np.abs(base[bg] - real[bg]).mean()) if bg.any() else float("nan"),
        "contrast_real": c_real,
        "contrast_synth": c_synth,
        "contrast_error": c_synth - c_real,
        "std_real": float(real[region].std()),
        "std_synth": float(synth[region].std()),
    }
