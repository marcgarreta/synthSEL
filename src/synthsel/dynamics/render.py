"""Heuristic rendering of mask changes into images (the training-free baseline).

Given a baseline image and an `EvolutionStep`, voxels that become lesion are painted with the
intensity statistics of lesion tissue, and voxels that stop being lesion are painted with the
statistics of the surrounding normal-appearing tissue. Everything outside the changed voxels is
copied from the baseline, so stable tissue is identical between time points by construction.

This is deliberately simple (no texture model): it is the baseline the diffusion inpainting
model has to beat on realism, while giving the same known change.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

from synthsel.dynamics.evolution import EvolutionStep
from synthsel.synthesis.copy_paste import STRUCT_26

# Median lesion-minus-surroundings contrast per channel, in z-score units, used for new lesions
# with no tissue of their own. FLAIR lesions are hyperintense and T1 lesions hypointense.
# Defaults are placeholders, re-estimated from data by `estimate_contrast`.
DEFAULT_CONTRAST = (2.0, -1.0)


def ring(mask: np.ndarray, inner: int, outer: int) -> np.ndarray:
    """Voxels between `inner` and `outer` 26-dilations of `mask`."""
    a = binary_dilation(mask, STRUCT_26, iterations=inner) if inner > 0 else mask
    b = binary_dilation(mask, STRUCT_26, iterations=outer)
    return b & ~a


def estimate_contrast(image: np.ndarray, lesions: np.ndarray, brain: np.ndarray
                      ) -> tuple[float, ...]:
    """Per-channel median lesion intensity minus median of a 2-3 voxel ring (z-score units)."""
    r = ring(lesions, 2, 3) & brain & ~lesions
    return tuple(float(np.median(image[c][lesions]) - np.median(image[c][r]))
                 for c in range(image.shape[0]))


def render_step(image: np.ndarray, before: np.ndarray, step: EvolutionStep,
                brain: np.ndarray, rng: np.random.Generator,
                contrast: tuple[float, ...] = DEFAULT_CONTRAST,
                texture_sigma: float = 1.0) -> np.ndarray:
    """Paint one evolution step into `image` (channels first, z-scored).

    Args:
        image: (C, X, Y, Z) image at the previous time point.
        before: lesion map (ids) at the previous time point.
        step: the evolution step to render.
        contrast: per-channel lesion contrast for new lesions.
        texture_sigma: smoothing (voxels) of the added noise, giving a little texture.
    """
    out = image.copy()
    after = step.labels
    for lid in np.unique(after[step.to_lesion]):
        region = step.to_lesion & (after == lid)
        own = (before == lid) & ~region
        for c in range(image.shape[0]):
            if own.sum() >= 5:  # growth: copy the lesion's own rim statistics
                rim = own & ring(~own, 0, 2)  # outer 2 voxels of the existing lesion
                src = image[c][rim if rim.sum() >= 5 else own]
                mean, std = float(np.median(src)), float(src.std())
            else:  # new lesion: local tissue plus the typical contrast
                bg = ring(region, 1, 3) & brain & (after == 0)
                base = image[c][bg] if bg.any() else image[c][brain]
                mean, std = float(np.median(base)) + contrast[c], float(base.std())
            noise = gaussian_filter(rng.normal(size=region.shape), texture_sigma)
            noise *= std / (noise[region].std() + 1e-8)
            out[c][region] = mean + noise[region]
    if step.to_healthy.any():
        healthy = brain & (after == 0) & ~step.to_healthy
        for c in range(image.shape[0]):
            bg = ring(step.to_healthy, 1, 3) & healthy
            src = image[c][bg] if bg.sum() >= 5 else image[c][healthy]
            noise = gaussian_filter(rng.normal(size=image.shape[1:]), texture_sigma)
            noise *= float(src.std()) / (noise[step.to_healthy].std() + 1e-8)
            out[c][step.to_healthy] = float(np.median(src)) + noise[step.to_healthy]
    # soften the seam: smooth only inside a 1-voxel band around the changed voxels
    changed = step.to_lesion | step.to_healthy
    band = binary_dilation(changed, STRUCT_26) & brain
    for c in range(image.shape[0]):
        smooth = gaussian_filter(out[c], 0.6)
        out[c][band] = smooth[band]
    out[:, ~brain] = 0
    return out


def naive_fill(image: np.ndarray, region: np.ndarray, lesion: np.ndarray, brain: np.ndarray,
               other: np.ndarray | None = None) -> np.ndarray:
    """Ring median for healthy voxels; ring median + lesion contrast of the patch for lesion.

    `other` (lesions outside the region) is left out of the healthy ring. Lesion tissue next to
    the region is recognised by its sign (brighter than the ring on FLAIR, darker on T1), so that
    CSF next to a lesion is not taken for lesion.
    """
    out = image.copy()
    other = np.zeros_like(region) if other is None else other
    bg = ring(region, 1, 3) & brain & ~region & ~other
    les_ctx = lesion.any()
    for c in range(image.shape[0]):
        base = float(np.median(image[c][bg])) if bg.any() else 0.0
        out[c][region & ~lesion] = base
        if les_ctx:
            sign = 1.0 if c == 0 else -1.0  # FLAIR lesions bright, T1 lesions dark
            near = ring(region, 0, 3) & ~region & brain
            # contrast of visible lesion tissue next to the region (rim case), else default
            visible = near & (sign * (image[c] - base) > 1.0)
            val = (float(np.median(image[c][visible])) if visible.sum() >= 5
                   else base + 2.0 * sign if c == 0 else base + sign)
            out[c][lesion] = val
    return out
