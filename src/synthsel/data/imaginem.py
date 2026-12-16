"""ImaginEM longitudinal dataset: listing, patient-level splits, loading and caching.

Layout as delivered (one folder per baseline/follow-up pair)::

    <root>/<COHORT>_<patient>_<NN>/<pair>_{flair,t1}_{baseline,followup}.nii.gz
    <root>/<COHORT>_<patient>_<NN>/<pair>_seg.nii.gz      0 = background, 1 = pre-existing
                                                          lesion, 2 = new lesion (3 in 2 pairs,
                                                          undocumented: treated as lesion)

All five volumes of a pair share one grid, so a pair can be cached as one stacked array.

Cache format (`build_cache`), one file per pair, `<cache>/<pair>.npz`-like directory of .npy
files so they can be memory-mapped by the patch sampler:

    image.npy   float16 (4, X, Y, Z): FLAIR_b, T1_b, FLAIR_f, T1_f, z-scored inside the brain
    seg.npy     uint8   (X, Y, Z): the delivered labels, cropped like the image
    meta.json   spacing, crop offset, original shape, affine, z-score statistics
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHANNELS = ("flair_baseline", "t1_baseline", "flair_followup", "t1_followup")


def patient_of(pair: str) -> str:
    """`MSVIS_017_03` -> `MSVIS_017`: pairs of one patient share everything but the suffix."""
    return pair.rsplit("_", 1)[0]


def list_pairs(root: str | Path) -> list[str]:
    """Pair folders under `root` that contain a segmentation, sorted."""
    root = Path(root)
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and (p / f"{p.name}_seg.nii.gz").exists())


def split_by_patient(pairs: list[str], fractions: tuple[float, float, float] = (0.7, 0.1, 0.2),
                     seed: int = 0) -> dict[str, list[str]]:
    """Train/val/test split at patient level, stratified by cohort prefix.

    Pairs of one patient are never in two splits. Within each cohort (MSVIS, TTO, FIS) the
    patients are shuffled with `seed` and cut by `fractions`.
    """
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    by_cohort: dict[str, list[str]] = {}
    for patient in sorted({patient_of(p) for p in pairs}):
        by_cohort.setdefault(patient.split("_", 1)[0], []).append(patient)
    assign: dict[str, str] = {}
    for patients in by_cohort.values():
        order = list(rng.permutation(patients))
        n = len(order)
        n_train = int(round(fractions[0] * n))
        n_val = int(round(fractions[1] * n))
        for i, pat in enumerate(order):
            assign[pat] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for p in pairs:
        out[assign[patient_of(p)]].append(p)
    return out


def zscore(image: np.ndarray, brain: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Z-score inside `brain`; voxels outside stay 0 (the tutor's normalisation choice)."""
    values = image[brain]
    mean, std = float(values.mean()), float(values.std())
    if std == 0:
        raise ValueError("constant image inside the brain")
    return np.where(brain, (image - mean) / std, 0.0).astype(np.float32), mean, std


def brain_bbox(brain: np.ndarray, margin: int = 4) -> tuple[slice, ...]:
    """Bounding box of the brain with a voxel margin, clipped to the volume."""
    idx = np.argwhere(brain)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, brain.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))


@dataclass
class Pair:
    """One cached pair, memory-mapped. `image[c]` follows `CHANNELS`."""

    name: str
    image: np.ndarray  # (4, X, Y, Z) float16
    seg: np.ndarray  # (X, Y, Z) uint8
    meta: dict

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(self.meta["spacing"])

    @property
    def brain(self) -> np.ndarray:
        return self.image[0] != 0

    def lesions(self, timepoint: str) -> np.ndarray:
        """Binary lesion mask at `baseline` (label 1) or `followup` (any label > 0)."""
        if timepoint == "baseline":
            return self.seg == 1
        if timepoint == "followup":
            return self.seg > 0
        raise ValueError(timepoint)


def load_raw_pair(root: str | Path, pair: str) -> tuple[dict[str, np.ndarray], np.ndarray,
                                                         tuple[float, ...]]:
    """The five NIfTI volumes of a pair as float32 arrays, plus affine and spacing."""
    import nibabel as nib

    folder = Path(root) / pair
    out = {}
    affine = None
    spacing = None
    for key in (*CHANNELS, "seg"):
        img = nib.load(folder / f"{pair}_{key}.nii.gz")
        out[key] = np.asanyarray(img.dataobj).astype(np.float32)
        if affine is None:
            affine, spacing = img.affine, tuple(float(z) for z in img.header.get_zooms()[:3])
    return out, affine, spacing


def lesion_index(mask: np.ndarray) -> list[list[int]]:
    """One row per 26-connected lesion: a voxel inside it (x, y, z) and its voxel count.

    Stored in the cache so the patch sampler can centre patches on lesions without labelling
    whole volumes at training time.
    """
    from scipy.ndimage import label

    from synthsel.synthesis.copy_paste import STRUCT_26

    labels, n = label(mask, structure=STRUCT_26)
    if n == 0:
        return []
    counts = np.bincount(labels.ravel())
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    starts = np.searchsorted(flat[order], np.arange(1, n + 1))
    rows = []
    for lid, start in zip(range(1, n + 1), starts, strict=True):
        idx = np.unravel_index(order[start + counts[lid] // 2], mask.shape)  # a middle voxel
        rows.append([int(i) for i in idx] + [int(counts[lid])])
    return rows


def resample_pair(vols: dict[str, np.ndarray], affine: np.ndarray, spacing: tuple[float, ...],
                  voxel: float) -> tuple[dict[str, np.ndarray], np.ndarray, tuple[float, ...]]:
    """Resample the five volumes of a pair to isotropic `voxel` mm.

    1 mm is the grid on which MSLesSeg and ISBI 2015 are delivered; the other sets are resampled to it.

    Images: cubic spline; labels: nearest neighbour; the brain (union of the non-zero voxels of
    the four skull-stripped images) is resampled linearly and thresholded at 0.5, and the images
    are set to 0 outside it, so interpolation does not leak signal into the background. Voxel
    edges are aligned (`grid_mode`), so the field of view is kept; the returned spacing is the
    exact one (the shape is rounded, so it can differ from `voxel` by < 0.5 %), and the affine is
    scaled and shifted to the new voxel centres.
    """
    from scipy.ndimage import zoom

    shape = np.asarray(vols["seg"].shape, float)
    new_shape = np.maximum(np.rint(shape * np.asarray(spacing) / voxel), 1)
    factor = new_shape / shape
    kw = {"zoom": factor, "grid_mode": True, "mode": "grid-constant"}
    brain = np.zeros(vols["seg"].shape, bool)
    for key in CHANNELS:
        brain |= vols[key] != 0
    brain_r = zoom(brain.astype(np.float32), order=1, **kw) > 0.5
    out = {}
    for key in CHANNELS:
        v = zoom(vols[key], order=3, **kw)
        v[~brain_r] = 0.0
        out[key] = v.astype(np.float32)
    out["seg"] = zoom(vols["seg"], order=0, **kw).astype(np.float32)
    new_spacing = tuple(float(s / f) for s, f in zip(spacing, factor, strict=True))
    a = np.asarray(affine, float).copy()
    scale = 1.0 / factor
    origin = (scale - 1.0) / 2.0  # centre of new voxel 0, in old voxel coordinates
    a[:3, 3] = a[:3, :3] @ origin + a[:3, 3]
    a[:3, :3] = a[:3, :3] * scale
    return out, a, new_spacing


def cache_pair(root: str | Path, pair: str, cache: str | Path,
               voxel: float | None = None) -> Path:
    """Z-score, crop to the brain and write one pair to `cache/<pair>/`. Returns the folder.

    `voxel`: resample to isotropic voxels of this size (mm) first; None keeps the native grid.
    """
    vols, affine, spacing = load_raw_pair(root, pair)
    native_spacing = spacing
    if voxel is not None:
        vols, affine, spacing = resample_pair(vols, affine, spacing, voxel)
    # Brain = union of non-zero voxels of all four images (skull-stripped as delivered).
    brain = np.zeros(vols["seg"].shape, bool)
    for key in CHANNELS:
        brain |= vols[key] != 0
    box = brain_bbox(brain)
    stats = {}
    stack = []
    for key in CHANNELS:
        own = vols[key] != 0  # each image normalised on its own non-zero support
        z, mean, std = zscore(vols[key], own)
        stats[key] = {"mean": mean, "std": std}
        stack.append(z[box])
    seg = np.rint(vols["seg"][box]).astype(np.uint8)
    out = Path(cache) / pair
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", np.stack(stack).astype(np.float16))
    np.save(out / "seg.npy", seg)
    meta = {"pair": pair, "spacing": spacing, "offset": [s.start for s in box],
            "shape": list(vols["seg"].shape), "affine": np.asarray(affine).tolist(),
            "native_spacing": native_spacing, "resampled_to": voxel,
            "zscore": stats, "labels": sorted(int(v) for v in np.unique(seg)),
            "lesions": {tp: lesion_index(seg == 1 if tp == "baseline" else seg > 0)
                        for tp in ("baseline", "followup")}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def load_cached(cache: str | Path, pair: str, mmap: bool = True) -> Pair:
    """A cached pair; arrays are memory-mapped unless `mmap` is False."""
    folder = Path(cache) / pair
    mode = "r" if mmap else None
    return Pair(pair, np.load(folder / "image.npy", mmap_mode=mode),
                np.load(folder / "seg.npy", mmap_mode=mode),
                json.loads((folder / "meta.json").read_text()))


def uncrop(volume: np.ndarray, meta: dict, fill: float = 0.0) -> np.ndarray:
    """Put a cropped volume back on the original grid of the pair."""
    out = np.full(meta["shape"], fill, dtype=volume.dtype)
    sl = tuple(slice(o, o + s) for o, s in zip(meta["offset"], volume.shape, strict=True))
    out[sl] = volume
    return out


def denormalise(volume: np.ndarray, meta: dict, channel: str) -> np.ndarray:
    """Z-scored volume back to the delivered intensity scale of `channel`."""
    s = meta["zscore"][channel]
    return np.where(volume != 0, volume * s["std"] + s["mean"], 0.0).astype(np.float32)
