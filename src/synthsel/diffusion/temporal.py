"""Training patches for temporal conditioning: generate a real follow-up from its baseline.

A 3D analogue of Long-MS-Diff (Mathur et al., 2025) on top of the inpainting model: the target
is the real follow-up patch (FLAIR, T1) of an ImaginEM pair, the region R is the whole brain in
the patch (the model generates the full follow-up, so it also learns the session-to-session
differences: noise, intensity, small misregistration), L marks every follow-up lesion, and three
extra conditioning channels give the previous visit: its FLAIR, its T1 and its lesion mask
(label 1, the lesions already present). With probability `p_prior` the previous visit is
withheld (zeros), as Long-MS-Diff drops its baseline, so the model cannot only copy it.

A share `p_new` of the patches is centred on a new lesion (label 2), the change the experiment
is about; the rest on a random brain voxel.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from synthsel.data.imaginem import CHANNELS, Pair, load_cached
from synthsel.diffusion.patches import TIMEPOINTS, crop

PRIOR_CHANNELS = 3  # previous FLAIR, previous T1, previous lesion mask


class TemporalPatches(Dataset):
    """Random (follow-up target, previous-visit condition) patches; `len` is nominal."""

    def __init__(self, cache: str, pairs: list[str], size: int = 96,
                 samples_per_epoch: int = 10_000, p_new: float = 0.5, p_prior: float = 0.35,
                 seed: int = 0):
        self.cache, self.pairs, self.size = cache, list(pairs), size
        self.n, self.p_new, self.p_prior, self.seed = samples_per_epoch, p_new, p_prior, seed
        self._pairs: dict[str, Pair] = {}
        self._new: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return self.n

    def pair(self, name: str) -> Pair:
        if name not in self._pairs:
            self._pairs[name] = load_cached(self.cache, name)
        return self._pairs[name]

    def new_voxels(self, name: str) -> np.ndarray:
        if name not in self._new:
            self._new[name] = np.argwhere(np.asarray(self.pair(name).seg) == 2)
        return self._new[name]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng((self.seed, idx, int(torch.randint(1 << 30, ()))))
        for _ in range(50):
            out = self._try(rng)
            if out is not None:
                return out
        raise RuntimeError("could not draw a valid temporal patch in 50 tries")

    def _try(self, rng: np.random.Generator) -> dict[str, torch.Tensor] | None:
        name = self.pairs[rng.integers(len(self.pairs))]
        pair = self.pair(name)
        image = np.asarray(pair.image, np.float32)  # (4, X, Y, Z): baseline FLAIR, T1, follow-up
        new = self.new_voxels(name)
        if len(new) and rng.uniform() < self.p_new:
            centre = new[rng.integers(len(new))]
        else:
            pts = np.argwhere(image[0, ::4, ::4, ::4] != 0) * 4
            if not len(pts):
                return None
            centre = pts[rng.integers(len(pts))]
        centre = centre + rng.integers(-self.size // 8, self.size // 8 + 1, 3)
        fu = crop(image[list(TIMEPOINTS["followup"])], centre, self.size)
        bl = crop(image[list(TIMEPOINTS["baseline"])], centre, self.size)
        seg = crop(np.asarray(pair.seg), centre, self.size)
        brain = (fu[0] != 0) | (bl[0] != 0)
        if brain.sum() < 0.2 * brain.size:
            return None
        zs = pair.meta.get("zscore", {})
        present = [zs.get(CHANNELS[c], {}) is not None for c in TIMEPOINTS["followup"]]
        prev_mask = (seg == 1) & brain
        prior = np.concatenate([bl, prev_mask[None].astype(np.float32)], axis=0)
        if rng.uniform() < self.p_prior:  # previous visit withheld
            prior = np.zeros_like(prior)
        return {
            "image": torch.from_numpy(fu),
            "region": torch.from_numpy(brain[None].astype(np.float32)),
            "lesion": torch.from_numpy(((seg > 0) & brain)[None].astype(np.float32)),
            "brain": torch.from_numpy(brain[None].astype(np.float32)),
            "present": torch.tensor(present, dtype=torch.float32),
            "prior": torch.from_numpy(prior.astype(np.float32)),
        }
