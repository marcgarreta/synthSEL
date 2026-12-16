"""3D patch sampler for training the inpainting model on cached ImaginEM pairs.

Every sample is a cubic patch from one time point of one pair (FLAIR + T1, z-scored), with a
region R to inpaint and the lesion mask L inside it. Three kinds of training region teach the
three operations the simulator needs, all with a real image as the target:

- ``lesion``: a whole real lesion plus a 1-3 voxel margin. L = real lesion voxels in R.
  Teaches painting a lesion (new lesions).
- ``rim``: the outer shell of a real lesion (its outer 1-3 voxels) plus a 0-1 voxel margin,
  with the lesion core left visible. Teaches painting a rim next to an existing core, i.e.
  concentric growth.
- ``healthy``: a random blob of normal-appearing tissue away from lesions. L = empty.
  Teaches painting healthy tissue (shrinkage, lesion filling).
- ``transplant`` (optional): the shape of a real lesion from another training scan, placed at
  the corresponding relative position of this scan's brain, on tissue with no lesion. L = empty
  and the target is the scan's own (healthy) tissue, so lesion filling is trained on the shapes
  and locations of real lesions (periventricular, confluent, elongated) instead of on blobs.
- ``random`` (optional): a random blob centred near the border of a real lesion (inside or
  outside it), with no rule on how it overlaps the lesion. L = the lesion voxels that fall in
  it. It gives the layouts the other kinds never make: part of a lesion with the rest visible
  (thick or eccentric growth), and normal tissue painted right against a visible lesion
  (shrinkage, filling with a tight mask), all with the real image as the target.

In the thesis the ``rim`` kind is called *shell* (it is purely geometric, not a paramagnetic
rim); the code keeps the name ``rim``.

Both time points of a pair are used as independent images (lesions at baseline = label 1, at
follow-up = any label), which doubles the data. Scans without lesions (healthy subjects) only
give the lesion-free kinds. With `source_p`, pairs are drawn by data source (name prefix before
the first "_"; see `source_of`) with the given probabilities.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, zoom
from torch.utils.data import Dataset

from synthsel.data.imaginem import CHANNELS, Pair, load_cached
from synthsel.dynamics.evolution import components, random_blob, shrink
from synthsel.synthesis.copy_paste import STRUCT_26

KIND_P = {"lesion": 0.4, "rim": 0.35, "healthy": 0.25}
LESION_KINDS = ("lesion", "rim", "random")  # need a lesion in the scan itself
# rim: shell depth (mm, uniform) and probability of a one-voxel healthy margin outside it.
# Deep shells (off by default, `big_p` = 0): with probability `big_p` the lesion is drawn in
# proportion to its volume instead of uniformly, so the few large lesions (most of the lesion
# volume) are used, and the shell depth is drawn from `deep` (mm), capped at `fit` x the
# lesion's largest inner distance so that a core is left.
RIM = {"depth": [0.8, 2.5], "margin_p": 0.5, "big_p": 0.0, "deep": [2.5, 5.0], "fit": 0.8}
# random: blob volume as a fraction of the lesion's (log-uniform), kept within `volume` mm^3,
# so the blob cuts the lesion instead of swallowing it (most lesions are small); how far
# (voxels) from the lesion border the blob centre may fall; and the probability that it falls
# inside the lesion rather than outside (border voxels outside a small lesion far outnumber
# those inside, so the side is drawn first)
RANDOM = {"rel_volume": [0.1, 2.0], "volume": [4.0, 1500.0], "reach": 3, "inside_p": 0.5}
TIMEPOINTS = {"baseline": (0, 1), "followup": (2, 3)}  # channels in the cached image
# transplant: fill margin (voxels, inclusive range), placement jitter (voxels, sd), donor window
# (voxels; larger lesions are skipped), and the CSF test: at most `max_csf` of the region may
# be darker than `csf_z` on FLAIR (z-score), since real lesions do not sit in the ventricles.
TRANSPLANT = {"margin": [0, 1], "jitter": 3.0, "window": 64, "csf_z": -1.0, "max_csf": 0.25,
              "tries": 10}


EXTERNAL = ("MSL", "OMSX", "ISBI", "LEMON")  # name prefixes written by prepare_scans.py


def source_of(name: str) -> str:
    """Data source of a cached scan, from its name: MSL_P1_T1 -> MSL, LEMON_010002 -> LEMON;
    every other name is an ImaginEM pair, whose prefix is the centre (FIS, MSVIS, TTO, ...)."""
    prefix = name.split("_", 1)[0]
    return prefix if prefix in EXTERNAL else "IMAGINEM"


def crop(array: np.ndarray, centre: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    """Cube of side `size` centred on `centre` (last 3 axes), padded with `fill` at the edges."""
    shape = np.asarray(array.shape[-3:])
    lo = np.asarray(centre) - size // 2
    hi = lo + size
    src_lo, src_hi = np.maximum(lo, 0), np.minimum(hi, shape)
    out = np.full((*array.shape[:-3], size, size, size), fill, dtype=array.dtype)
    dst = tuple(slice(int(a - b), int(c - b)) for a, b, c in zip(src_lo, lo, src_hi, strict=True))
    src = tuple(slice(int(a), int(b)) for a, b in zip(src_lo, src_hi, strict=True))
    out[(..., *dst)] = array[(..., *src)]
    return out


def _resize_axis(x: np.ndarray, axis: int, n: int) -> np.ndarray:
    """Linear resampling of `x` to length `n` along `axis` (end points kept)."""
    m = x.shape[axis]
    pos = np.linspace(0, m - 1, n)
    i0 = np.clip(np.floor(pos).astype(int), 0, m - 1)
    i1 = np.clip(i0 + 1, 0, m - 1)
    w = (pos - i0).reshape([-1 if a == axis else 1 for a in range(x.ndim)])
    return np.take(x, i0, axis=axis) * (1 - w) + np.take(x, i1, axis=axis) * w


def scanner_augment(image: np.ndarray, rng: np.random.Generator, p: float = 0.8,
                    max_gamma: float = 0.3, max_bias: float = 0.15, thick_p: float = 0.3,
                    thick: tuple[float, float] = (2.0, 3.5), blur_p: float = 0.2,
                    max_blur: float = 0.8, noise_p: float = 0.3, max_noise: float = 0.1
                    ) -> np.ndarray:
    """Simulate another scanner on a patch (C, X, Y, Z): one random transform per contrast,
    applied to the whole patch, so context and region to repaint change together and the
    model learns to paint tissue that matches its surroundings rather than ImaginEM's look.

    Per contrast, inside the brain (voxels outside stay 0): gamma exp(U(-max_gamma, max_gamma))
    on the intensities mapped to [0, 1] by the patch's own min and max, a smooth multiplicative
    bias field, then mapped back; with probability `thick_p`, thick slices along a random axis
    (Gaussian blur with FWHM = k voxels, k in `thick`, downsampled by k and linearly
    upsampled); with probability `blur_p`, a slight isotropic blur; with probability `noise_p`,
    Gaussian noise. With probability 1 - `p` the patch is returned unchanged.
    """
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, zoom

    if rng.uniform() >= p:
        return image
    out = image.astype(np.float32, copy=True)
    brain = image[0] != 0
    if not brain.any():
        return image
    for c in range(out.shape[0]):
        x = out[c]
        v = x[brain]
        lo, hi = float(v.min()), float(v.max())
        if hi - lo > 1e-6:
            gamma = np.exp(rng.uniform(-max_gamma, max_gamma))
            u = np.clip((x - lo) / (hi - lo), 0.0, 1.0) ** gamma
            coarse = rng.normal(0.0, rng.uniform(0.0, max_bias), (4, 4, 4))
            field = zoom(coarse, [s / 4 for s in x.shape], order=1)[: x.shape[0], : x.shape[1],
                                                                    : x.shape[2]]
            x = lo + u * np.exp(field) * (hi - lo)
        if rng.uniform() < thick_p:
            axis = int(rng.integers(3))
            k = rng.uniform(*thick)
            x = gaussian_filter1d(x, k / 2.355, axis=axis)
            n = x.shape[axis]
            x = _resize_axis(_resize_axis(x, axis, max(2, round(n / k))), axis, n)
        if rng.uniform() < blur_p:
            x = gaussian_filter(x, rng.uniform(0.0, max_blur))
        if rng.uniform() < noise_p:
            x = x + rng.normal(0.0, rng.uniform(0.0, max_noise), x.shape)
        out[c] = np.where(brain, x, 0.0)
    return out


class InpaintPatches(Dataset):
    """Random training patches; `len` is nominal (`samples_per_epoch`), sampling is random."""

    def __init__(self, cache: str, pairs: list[str], size: int = 96,
                 samples_per_epoch: int = 10_000, kind_p: dict[str, float] | None = None,
                 min_lesion_voxels: int = 8, seed: int = 0, augment: bool = False,
                 source_p: dict[str, float] | None = None, transplant: dict | None = None,
                 rim: dict | None = None, random_region: dict | None = None):
        self.cache, self.pairs, self.size = cache, list(pairs), size
        self.rim = {**RIM, **(rim or {})}
        self.rnd = {**RANDOM, **(random_region or {})}
        self.augment = augment  # scanner_augment on every patch (training only)
        self.n = samples_per_epoch
        kp = kind_p or KIND_P
        self.kinds, self.kind_p = list(kp), np.asarray(list(kp.values())) / sum(kp.values())
        self.min_vox = min_lesion_voxels
        self.seed = seed
        self.tx = {**TRANSPLANT, **(transplant or {})}
        self._open: dict[str, Pair] = {}
        self._donors: list[str] | None = None
        self.groups: list[list[str]] | None = None
        if source_p:  # every source in the data needs a probability, so none is dropped silently
            by: dict[str, list[str]] = {}
            for n in self.pairs:
                by.setdefault(source_of(n), []).append(n)
            missing = sorted(set(by) - set(source_p))
            if missing:
                raise ValueError(f"no source_p for {missing} (sources: {sorted(by)})")
            keep = [s for s in source_p if s in by and source_p[s] > 0]
            self.groups = [by[s] for s in keep]
            p = np.asarray([source_p[s] for s in keep], float)
            self.group_p = p / p.sum()

    def __len__(self) -> int:
        return self.n

    def pair(self, name: str) -> Pair:
        if name not in self._open:  # memory-mapped, opened once per worker
            self._open[name] = load_cached(self.cache, name)
        return self._open[name]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # torch RNG differs per worker and per epoch, so patches are not repeated
        rng = np.random.default_rng((self.seed, idx, int(torch.randint(1 << 30, ()))))
        # A failed draw (region off the brain, lesion too small, ...) is retried on the SAME
        # scan, so scans that fail more often (those with lesions) are not under-sampled and
        # the share of each source stays the one of `source_p`. A new scan is drawn only if
        # one keeps failing.
        for _ in range(5):
            name = self._pick_pair(rng)
            for _ in range(20):
                out = self._try(rng, name)
                if out is not None:
                    return out
        raise RuntimeError("could not draw a valid patch in 5 scans x 20 tries")

    def _pick_pair(self, rng: np.random.Generator) -> str:
        if self.groups is None:
            return self.pairs[rng.integers(len(self.pairs))]
        g = self.groups[rng.choice(len(self.groups), p=self.group_p)]
        return g[rng.integers(len(g))]

    def _try(self, rng: np.random.Generator, name: str) -> dict[str, torch.Tensor] | None:
        pair = self.pair(name)
        tp = "baseline" if rng.uniform() < 0.5 else "followup"
        kind = self.kinds[rng.choice(len(self.kinds), p=self.kind_p)]
        index = [r for r in pair.meta["lesions"][tp] if r[3] >= self.min_vox]
        if kind in LESION_KINDS and not index:
            if pair.meta["lesions"][tp]:
                return None  # only lesions too small to use: draw again, as before
            # a scan without lesions (healthy subject): one of the lesion-free kinds instead
            free = [i for i, k in enumerate(self.kinds) if k not in LESION_KINDS]
            if not free:
                return None
            p = self.kind_p[free] / self.kind_p[free].sum()
            kind = self.kinds[free[rng.choice(len(free), p=p)]]
        placed, deep = None, False
        if kind == "healthy":
            centre = self._healthy_centre(pair, rng)
            if centre is None:
                return None
        elif kind == "transplant":
            placed = self._transplant(pair, tp, rng)
            if placed is None:
                return None
            wlo, wregion = placed
            centre = wlo + np.asarray(wregion.shape) // 2
        elif kind == "rim" and self.rim["big_p"] > 0 and rng.uniform() < self.rim["big_p"]:
            size = np.asarray([r[3] for r in index], float)
            centre = np.asarray(index[rng.choice(len(index), p=size / size.sum())][:3])
            deep = True
        else:
            centre = np.asarray(index[rng.integers(len(index))][:3])
        jitter = rng.integers(-self.size // 8, self.size // 8 + 1, 3)
        pc = centre + jitter
        ch = TIMEPOINTS[tp]
        image = crop(np.asarray(pair.image[list(ch)], np.float32), pc, self.size)
        seg = crop(np.asarray(pair.seg), pc, self.size)
        if self.augment:
            image = scanner_augment(image, rng)
        lesions = (seg == 1) if tp == "baseline" else (seg > 0)
        brain = image[0] != 0
        local = centre - (pc - self.size // 2)  # the centre voxel inside the patch
        if kind == "transplant":
            # the window in patch coordinates (crop is centred, as for the image)
            region = crop(wregion, pc - wlo, self.size, fill=False)
            if region.sum() != wregion.sum():  # the whole lesion shape must fit in the patch
                return None
        elif kind == "healthy":
            region = self._healthy_region(local, lesions, brain, pair.spacing, rng)
        else:
            comps = components(lesions)
            lid = comps[tuple(local)]
            if lid == 0:
                return None
            lesion = comps == lid
            if kind == "lesion":
                margin = int(rng.integers(1, 4))
                region = binary_dilation(lesion, STRUCT_26, iterations=margin)
            elif kind == "random":
                region = self._random_region(lesion, brain, pair.spacing, rng)
            else:  # rim: outer shell of the lesion plus a small margin
                lo, hi = self.rim["deep"] if deep else self.rim["depth"]
                if deep:  # keep a core: at most `fit` of the lesion's inner radius
                    inner = float(distance_transform_edt(lesion, sampling=pair.spacing).max())
                    hi = max(lo, min(hi, self.rim["fit"] * inner))
                depth = float(rng.uniform(lo, hi))
                core = shrink(lesion, depth, pair.spacing)
                if not core.any() or core.sum() == lesion.sum():
                    return None
                region = lesion & ~core
                if rng.uniform() < self.rim["margin_p"]:
                    region = binary_dilation(region, STRUCT_26) & ~core
        if region is None:
            return None
        region &= brain
        if region.sum() < 4:
            return None
        lesion_mask = region & lesions
        zs = pair.meta.get("zscore", {})
        present = [zs.get(CHANNELS[c], {}) is not None for c in ch]  # None = contrast missing
        return {
            "image": torch.from_numpy(image),
            "region": torch.from_numpy(region[None].astype(np.float32)),
            "lesion": torch.from_numpy(lesion_mask[None].astype(np.float32)),
            "brain": torch.from_numpy(brain[None].astype(np.float32)),
            # every lesion in the patch (also outside R); used by the evaluation baselines
            "lesions": torch.from_numpy(lesions[None].astype(np.float32)),
            "present": torch.tensor(present, dtype=torch.float32),
        }

    # --- transplant ---------------------------------------------------------------------
    def _donor_names(self) -> list[str]:
        """Training scans with at least one lesion (read from meta.json, arrays not opened)."""
        if self._donors is None:
            self._donors = []
            for n in self.pairs:
                meta = json.loads((Path(self.cache) / n / "meta.json").read_text())
                if meta["lesions"]["followup"]:
                    self._donors.append(n)
        return self._donors

    def _donor_shape(self, rng: np.random.Generator, spacing: tuple[float, ...]
                     ) -> tuple[np.ndarray, np.ndarray] | None:
        """A real lesion of a random training scan: its mask cropped to its bounding box and
        resampled to `spacing`, and the relative position of its centre in the donor brain
        (cached volumes are cropped to the brain, so position / shape is in [0, 1])."""
        donors = self._donor_names()
        if not donors:
            return None
        donor = self.pair(donors[rng.integers(len(donors))])
        tp = "baseline" if rng.uniform() < 0.5 else "followup"
        idx = [r for r in donor.meta["lesions"][tp] if r[3] >= self.min_vox]
        if not idx:
            return None
        row = idx[rng.integers(len(idx))]
        c = np.asarray(row[:3])
        w = int(self.tx["window"])
        seg = crop(np.asarray(donor.seg), c, w)
        les = (seg == 1) if tp == "baseline" else (seg > 0)
        comps = components(les)
        lid = comps[w // 2, w // 2, w // 2]
        if lid == 0:
            return None
        mask = comps == lid
        if mask[[0, -1]].any() or mask[:, [0, -1]].any() or mask[:, :, [0, -1]].any():
            return None  # larger than the window: skip rather than cut it
        nz = np.argwhere(mask)
        lo, hi = nz.min(0), nz.max(0) + 1
        mask = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        factor = np.asarray(donor.spacing) / np.asarray(spacing)
        if not np.allclose(factor, 1.0, atol=0.02):
            mask = zoom(mask.astype(np.float32), factor, order=1) > 0.5
            if not mask.any():
                return None
        rel = (c - w // 2 + (lo + hi) / 2) / np.asarray(donor.seg.shape)  # bbox centre
        return mask, rel

    def _transplant(self, pair: Pair, tp: str, rng: np.random.Generator
                    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Place a donor lesion shape in lesion-free tissue of `pair` at time point `tp`.

        Returns (lower corner of a window in volume voxels, region mask in that window), or
        None after `tries` failed placements. Rejected: any voxel outside the brain or within 2
        voxels of a lesion of this scan, or more than `max_csf` of the region darker than
        `csf_z` on FLAIR. Left-right mirroring (shape and position together) with p = 0.5.
        """
        tx = self.tx
        vol = np.asarray(pair.seg.shape)
        for _ in range(int(tx["tries"])):
            got = self._donor_shape(rng, pair.spacing)
            if got is None:
                continue
            mask, rel = got
            if rng.uniform() < 0.5:  # axis 0 is left-right in the cached orientation
                mask, rel = mask[::-1], np.asarray([1 - rel[0], rel[1], rel[2]])
            target = np.rint(rel * vol + rng.normal(0.0, tx["jitter"], 3)).astype(int)
            bs = np.asarray(mask.shape)
            lo = target - bs // 2
            margin = int(rng.integers(tx["margin"][0], tx["margin"][1] + 1))
            pad = margin + 3
            wlo, whi = lo - pad, lo + bs + pad
            if np.any(wlo < 0) or np.any(whi > vol):
                continue
            region = np.zeros(whi - wlo, bool)
            region[pad:pad + bs[0], pad:pad + bs[1], pad:pad + bs[2]] = mask
            if margin:
                region = binary_dilation(region, STRUCT_26, iterations=margin)
            sl = tuple(slice(int(a), int(b)) for a, b in zip(wlo, whi, strict=True))
            flair = np.asarray(pair.image[TIMEPOINTS[tp][0]][sl], np.float32)
            if (region & (flair == 0)).any():
                continue
            seg = np.asarray(pair.seg[sl])
            les = (seg == 1) if tp == "baseline" else (seg > 0)
            if les.any() and (region & binary_dilation(les, STRUCT_26, iterations=2)).any():
                continue
            if ((flair < tx["csf_z"]) & region).sum() > tx["max_csf"] * region.sum():
                continue
            return wlo, region
        return None

    # --- random ---------------------------------------------------------------------------
    def _random_region(self, lesion: np.ndarray, brain: np.ndarray, spacing: tuple[float, ...],
                       rng: np.random.Generator) -> np.ndarray | None:
        """A smooth blob of `rel_volume` times the lesion volume (log-uniform, clipped to
        `volume` mm^3) centred on a brain voxel at most `reach` voxels from the border of
        `lesion`, inside it with probability `inside_p` and outside it otherwise; cut at the
        patch edge."""
        reach = int(self.rnd["reach"])
        outer = binary_dilation(lesion, STRUCT_26, iterations=reach)
        inner = binary_erosion(lesion, STRUCT_26, iterations=reach)
        side = lesion if rng.uniform() < self.rnd["inside_p"] else ~lesion
        band = np.argwhere(outer & ~inner & brain & side)
        if len(band) == 0:
            return None
        c = band[rng.integers(len(band))]
        lesion_mm3 = float(lesion.sum()) * float(np.prod(spacing))
        rel = np.exp(rng.uniform(*np.log(self.rnd["rel_volume"])))
        vol = float(np.clip(rel * lesion_mm3, *self.rnd["volume"]))
        blob = random_blob(vol, spacing, rng)
        lo = c - np.asarray(blob.shape) // 2
        dst_lo = np.maximum(lo, 0)
        dst_hi = np.minimum(lo + np.asarray(blob.shape), lesion.shape)
        if np.any(dst_hi <= dst_lo):
            return None
        region = np.zeros(lesion.shape, bool)
        region[tuple(slice(int(a), int(b)) for a, b in zip(dst_lo, dst_hi, strict=True))] = blob[
            tuple(slice(int(a - b), int(c_ - b)) for a, c_, b in zip(dst_lo, dst_hi, lo,
                                                                     strict=True))]
        return region

    def _healthy_centre(self, pair: Pair, rng: np.random.Generator) -> np.ndarray | None:
        """A random brain voxel (sampled from a coarse grid to stay cheap)."""
        sub = np.asarray(pair.image[0, ::4, ::4, ::4]) > 0.5  # bright-ish: WM on FLAIR z-score
        pts = np.argwhere(sub)
        if len(pts) == 0:
            return None
        return pts[rng.integers(len(pts))] * 4

    def _healthy_region(self, centre: np.ndarray, lesions: np.ndarray, brain: np.ndarray,
                        spacing: tuple[float, ...], rng: np.random.Generator
                        ) -> np.ndarray | None:
        vol = float(np.exp(rng.uniform(np.log(15), np.log(400))))
        blob = random_blob(vol, spacing, rng)
        bs = np.asarray(blob.shape)
        lo = centre - bs // 2
        if np.any(lo < 0) or np.any(lo + bs > lesions.shape):
            return None
        region = np.zeros(lesions.shape, bool)
        sl = tuple(slice(int(a), int(a + b)) for a, b in zip(lo, bs, strict=True))
        region[sl] = blob
        near = binary_dilation(lesions, STRUCT_26, iterations=2)
        if (region & near).any() or (region & ~brain).any():
            return None
        return region
