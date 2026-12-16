"""CarveMix (Zhang X. et al., MICCAI 2021), as in the official code.

A port of `generate_new_sample` and `get_distance` from `Task100_ATLASwithCarveMix/
Simple_CarveMix.py` of https://github.com/ZhangxinruBIT/CarveMix (the version MSRepaint compares
against), extended only to several contrasts sharing one carved region:

1. signed distance map of the donor's lesion mask: negative inside the lesions (distance to the
   background), positive outside (distance to the lesions), in mm;
2. c ~ Beta(1, 1) mapped to [-1, 1]; lam = c * min(d) / 2 if c > 0 (a threshold inside the
   lesions: an eroded part of them), else c * min(d) (a band of up to |min(d)| mm around them);
3. carved region = d < lam; image and label are replaced inside it by the donor's (hard
   replacement, no blending and no intensity harmonisation, as in the official code).

Both images must be on the same grid (CarveMix works in a common space; here MNI152 1 mm).

`harmonise=True` is our addition, not in the official code: before the paste, every donor
contrast is mapped linearly so that its brain mean and SD equal the target's (brain = voxels
> 0). The official code assumes both images on one intensity scale; the raw ISBI 2015 sessions
are not (FLAIR brain means of about 500 in 9 sessions and 16,000-39,000 in the other 12), so
without it half of the pairs paste lesions 30-50 times too bright or too dark. The carved
region and the label depend only on the donor mask and `rng`, so they are the same either way.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def signed_distance(label: np.ndarray, spacing: tuple[float, ...]) -> np.ndarray:
    """`get_distance` of the official code: -EDT inside the label, +EDT outside (mm)."""
    f = label > 0
    return np.where(f, -distance_transform_edt(f, sampling=spacing),
                    distance_transform_edt(~f, sampling=spacing))


def match_scale(image_b: np.ndarray, image_a: np.ndarray) -> np.ndarray:
    """Map each contrast of B linearly onto A's brain mean and SD; 0 (outside) stays 0."""
    out = np.zeros_like(image_b, dtype=np.float32)
    for c in range(image_b.shape[0]):
        a, b = image_a[c] > 0, image_b[c] > 0
        ma, sa = image_a[c][a].mean(), image_a[c][a].std()
        mb, sb = image_b[c][b].mean(), image_b[c][b].std()
        out[c] = np.where(b, np.clip((image_b[c] - mb) / sb * sa + ma, 0, None), 0)
    return out


def carvemix(image_a: np.ndarray, image_b: np.ndarray, label_a: np.ndarray, label_b: np.ndarray,
             spacing: tuple[float, ...], rng: np.random.Generator, harmonise: bool = False
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One CarveMix sample: target A receives the carved lesion region of donor B.

    `image_*` are (C, X, Y, Z), `label_*` (X, Y, Z) binary. Returns the mixed image, the mixed
    label, the carved region (bool) and lam (mm). Raises ValueError if B has no lesion.
    """
    if not label_b.any():
        raise ValueError("the donor has no lesion")
    if image_a.shape != image_b.shape or label_a.shape != label_b.shape:
        raise ValueError("CarveMix needs both images on the same grid")
    dis = signed_distance(label_b, spacing)
    c = (rng.beta(1, 1) - 0.5) * 2  # [-1, 1]
    lam = c * dis.min() / 2 if c > 0 else c * dis.min()
    mask = dis < lam
    if harmonise:
        image_b = match_scale(image_b, image_a)
    new_image = np.where(mask[None], image_b, image_a)
    new_label = np.where(mask, label_b, label_a).astype(np.uint8)
    return new_image, new_label, mask, float(lam)
