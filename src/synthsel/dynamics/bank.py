"""A bank of real lesions (shape + image crop) from donor patients.

New lesions in the simulator take the *shape* of a real lesion from another patient (training
split), so that every renderer works on the same, realistic masks. The CarveMix renderer also
uses the donor's *intensities* (copy-paste, Zhang X. et al., MICCAI 2021); the other renderers
paint the shape themselves.

Donor and recipient voxel sizes differ slightly in ImaginEM (0.86 to 0.94 mm); crops are used
at their native voxel grid, which changes lesion volume by at most ~10 %, and the recorded
volume is always the one measured on the recipient grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation

from synthsel.data.imaginem import load_cached
from synthsel.dynamics.evolution import components
from synthsel.synthesis.copy_paste import STRUCT_26


@dataclass
class BankLesion:
    donor: str
    mask: np.ndarray  # bool crop, the lesion
    image: np.ndarray  # (C, ...) z-scored crop around it (lesion + margin)
    volume_mm3: float


class LesionBank:
    """Real lesions with volume in [min_mm3, max_mm3], cropped with a `margin`-voxel border."""

    def __init__(self, cache: str, donors: list[str], max_lesions: int = 2000,
                 min_mm3: float = 15.0, max_mm3: float = 400.0, margin: int = 4,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        self.items: list[BankLesion] = []
        per_donor = max(1, max_lesions // max(1, len(donors)))
        for name in rng.permutation(donors):
            pair = load_cached(cache, str(name), mmap=True)
            voxel = float(np.prod(pair.spacing))
            index = [r for r in pair.meta["lesions"]["baseline"]
                     if min_mm3 <= r[3] * voxel <= max_mm3]
            for r in rng.permutation(len(index))[:per_donor]:
                x, y, z, _ = index[r]
                half = 24
                lo = np.maximum(np.array([x, y, z]) - half, 0)
                hi = np.minimum(np.array([x, y, z]) + half, pair.seg.shape)
                sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
                seg = np.asarray(pair.seg[sl]) == 1
                lab = components(seg)
                lid = lab[x - lo[0], y - lo[1], z - lo[2]]
                if lid == 0:
                    continue
                m = lab == lid
                idx = np.argwhere(m)
                a = np.maximum(idx.min(0) - margin, 0)
                b = np.minimum(idx.max(0) + margin + 1, m.shape)
                box = tuple(slice(int(p), int(q)) for p, q in zip(a, b, strict=True))
                # skip lesions touching another lesion within the margin (not isolable)
                others = seg[box] & ~m[box]
                if (binary_dilation(m[box], STRUCT_26, iterations=margin) & others).any():
                    continue
                img = np.asarray(pair.image[0:2][(slice(None), *sl)], np.float32)[
                    (slice(None), *box)]
                self.items.append(BankLesion(str(name), m[box].copy(), img,
                                             float(m.sum()) * voxel))
            if len(self.items) >= max_lesions:
                break
        if not self.items:
            raise ValueError("empty lesion bank")

    def __len__(self) -> int:
        return len(self.items)

    def sample(self, rng: np.random.Generator) -> tuple[np.ndarray, BankLesion]:
        """A random lesion: (its mask crop, the full record)."""
        item = self.items[int(rng.integers(len(self.items)))]
        return item.mask, item
