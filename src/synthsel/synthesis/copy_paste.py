"""Copy-paste lesion synthesis, in the style of CarveMix (Zhang X. et al., 2021).

Real lesions are cut from a donor scan together with a thin margin of surrounding tissue and
pasted into a recipient scan. The pipeline, per donor:

1. Register the donor FLAIR to the recipient FLAIR (affine), so that a lesion lands at the
   anatomically matching place (periventricular lesions stay periventricular).
2. Split the donor lesion mask into 26-connected lesions and keep those whose placement is
   valid in the recipient: inside the brain, away from the recipient's own lesions, and not
   mostly in CSF.
3. Shift the donor intensities so that the margin around the lesion matches the recipient's
   tissue there, and blend with a weight that is 1 inside the lesion and falls linearly to 0
   across the margin.

Differences from the original CarveMix: CarveMix pastes into images already in a common space
and pastes the carved region with a hard edge. Here the donor is registered to each recipient,
and the edge is blended after a local intensity match, so no seam is left at the margin.

All array functions work on volumes on the recipient grid; only `register_affine` deals with
images on different grids.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, distance_transform_edt, generate_binary_structure, label

STRUCT_26 = generate_binary_structure(3, 3)


@dataclass
class PastedLesion:
    """Record of one pasted lesion, written to the metadata JSON."""

    index: int  # value of this lesion in the pasted-lesion mask
    donor: str
    donor_component: int
    volume_mm3: float
    margin_mm: float
    centroid_vox: tuple[int, int, int]
    intensity_shift: float  # added to the donor (z-score units) to match the recipient
    donor_contrast: float  # see `lesion_contrast`, measured on the donor before pasting

    def to_dict(self) -> dict:
        return asdict(self)


def lesion_contrast(image: np.ndarray, lesion: np.ndarray, brain: np.ndarray) -> float:
    """Median lesion intensity minus the median of a ring 2 to 3 voxels around it.

    On a z-scored image the result is in units of the brain's standard deviation.
    """
    inner = binary_dilation(lesion, STRUCT_26)
    ring = binary_dilation(inner, STRUCT_26, iterations=2) & ~inner & brain
    if not ring.any():
        return 0.0
    return float(np.median(image[lesion]) - np.median(image[ring]))


def zscore(image: np.ndarray, brain: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Z-score inside the brain; background stays 0. Returns the image, mean and std."""
    values = image[brain]
    mean, std = float(values.mean()), float(values.std())
    if std == 0:
        raise ValueError("constant image inside the brain")
    out = np.where(brain, (image - mean) / std, 0.0).astype(np.float32)
    return out, mean, std


def csf_mask(t1: np.ndarray, brain: np.ndarray, percentile: float = 15.0) -> np.ndarray:
    """Rough CSF mask: the darkest voxels of the T1 inside the brain.

    A heuristic for rejecting placements in the ventricles or sulci, not a segmentation.
    """
    threshold = np.percentile(t1[brain], percentile)
    return brain & (t1 < threshold)


def carve_weight(lesion: np.ndarray, margin_mm: float,
                 spacing: tuple[float, ...]) -> np.ndarray:
    """Blending weight: 1 inside the lesion, falling linearly to 0 at `margin_mm` outside it."""
    if margin_mm <= 0:
        return lesion.astype(np.float32)
    dist = distance_transform_edt(~lesion, sampling=spacing)  # mm to the nearest lesion voxel
    return np.clip(1.0 - dist / margin_mm, 0.0, 1.0).astype(np.float32)


def placement_ok(lesion: np.ndarray, region: np.ndarray, brain: np.ndarray,
                 forbidden: np.ndarray, csf: np.ndarray, max_csf_fraction: float = 0.1) -> bool:
    """Whether a lesion (with its carved `region`) can be pasted here.

    The whole carved region must be inside the brain and clear of `forbidden` voxels
    (existing lesions plus a safety ring), and at most `max_csf_fraction` of the lesion may
    fall on CSF.
    """
    if not lesion.any():
        return False
    if (region & ~brain).any() or (region & forbidden).any():
        return False
    return float((lesion & csf).sum()) / float(lesion.sum()) <= max_csf_fraction


def paste(recipient: np.ndarray, donor: np.ndarray, lesion: np.ndarray, weight: np.ndarray,
          ) -> tuple[np.ndarray, float]:
    """Blend the donor into the recipient with `weight`, after a local intensity match.

    The donor is shifted so that the median of the margin ring (weight between 0 and 1,
    outside the lesion) equals the recipient's median there. Lesion contrast relative to the
    surrounding tissue is therefore kept. Returns the new image and the shift applied.
    """
    ring = (weight > 0) & ~lesion
    shift = float(np.median(recipient[ring]) - np.median(donor[ring])) if ring.any() else 0.0
    out = recipient.copy()
    region = weight > 0
    out[region] = (weight[region] * (donor[region] + shift)
                   + (1.0 - weight[region]) * recipient[region])
    return out, shift


def register_affine(fixed: np.ndarray, fixed_affine: np.ndarray, moving: np.ndarray,
                    moving_affine: np.ndarray, seed: int = 0) -> sitk.Transform:
    """Affine registration of `moving` onto `fixed` (both skull-stripped), by Mattes MI.

    The arrays are in nibabel (i, j, k) order with their NIfTI affines. Pass the original,
    non-negative intensities: the moments initialiser uses intensity as mass, so z-scored
    images (negative inside the brain) give a wrong starting position.
    """
    if fixed.min() < 0 or moving.min() < 0:
        raise ValueError("register_affine needs non-negative images (use the original FLAIR)")
    f, m = _to_sitk(fixed, fixed_affine), _to_sitk(moving, moving_affine)
    init = sitk.CenteredTransformInitializer(f, m, sitk.AffineTransform(3),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.05, seed)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4,
                                                 numberOfIterations=200)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SetInitialTransform(init, inPlace=False)
    return reg.Execute(f, m)


def resample_to(moving: np.ndarray, moving_affine: np.ndarray, fixed_shape: tuple[int, ...],
                fixed_affine: np.ndarray, transform: sitk.Transform,
                nearest: bool = False) -> np.ndarray:
    """Resample `moving` onto the fixed grid with `transform`; nearest neighbour for labels."""
    ref = _to_sitk(np.zeros(fixed_shape, np.float32), fixed_affine)
    interp = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    out = sitk.Resample(_to_sitk(moving, moving_affine), ref, transform, interp, 0.0)
    return sitk.GetArrayFromImage(out).transpose(2, 1, 0)


def _to_sitk(array: np.ndarray, affine: np.ndarray) -> sitk.Image:
    """NIfTI (RAS world) array and affine to a SimpleITK image (LPS world)."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(array.transpose(2, 1, 0), np.float32))
    ras_to_lps = np.diag([-1.0, -1.0, 1.0])
    rot = ras_to_lps @ affine[:3, :3]
    spacing = np.linalg.norm(rot, axis=0)
    img.SetSpacing(tuple(float(s) for s in spacing))
    img.SetOrigin(tuple(float(o) for o in ras_to_lps @ affine[:3, 3]))
    img.SetDirection(tuple(float(d) for d in (rot / spacing).ravel()))
    return img


def paste_from_donor(
    recipient: np.ndarray, brain: np.ndarray, forbidden: np.ndarray, csf: np.ndarray,
    donor: np.ndarray, donor_components: np.ndarray, spacing: tuple[float, ...],
    donor_name: str, n_wanted: int, rng: np.random.Generator,
    min_mm3: float = 10.0, max_mm3: float = 3000.0, margin_range_mm: tuple[float, float] = (1, 3),
    max_csf_fraction: float = 0.1, min_contrast: float | None = None, start_index: int = 1,
) -> tuple[np.ndarray, np.ndarray, list[PastedLesion]]:
    """Paste up to `n_wanted` lesions of one donor (already on the recipient grid).

    Args:
        recipient: z-scored recipient FLAIR.
        brain: recipient brain mask.
        forbidden: voxels no carved region may touch (existing lesions plus a ring).
        csf: rough CSF mask of the recipient.
        donor: z-scored donor FLAIR, resampled to the recipient grid.
        donor_components: donor lesions on the recipient grid, labelled 1..N.
        spacing: recipient voxel size in mm.
        min_contrast: skip donor lesions fainter than this (`lesion_contrast` on the donor);
            None keeps all.
        start_index: label given to the first pasted lesion in the returned mask.

    Returns:
        The new image, a mask of pasted lesions labelled from `start_index`, and the records.
    """
    voxel_mm3 = float(np.prod(spacing))
    image = recipient.copy()
    pasted = np.zeros(recipient.shape, np.int16)
    blocked = forbidden.copy()
    records: list[PastedLesion] = []
    ids = np.unique(donor_components)
    ids = ids[ids > 0]
    for comp in rng.permutation(ids):
        if len(records) >= n_wanted:
            break
        lesion = donor_components == comp
        volume = float(lesion.sum()) * voxel_mm3
        if not min_mm3 <= volume <= max_mm3:
            continue
        margin = float(rng.uniform(*margin_range_mm))
        weight = carve_weight(lesion, margin, spacing)
        region = weight > 0
        if not placement_ok(lesion, region, brain, blocked, csf, max_csf_fraction):
            continue
        contrast = lesion_contrast(donor, lesion, brain & (donor != 0))
        if min_contrast is not None and contrast < min_contrast:
            continue
        image, shift = paste(image, donor, lesion, weight)
        idx = start_index + len(records)
        pasted[lesion] = idx
        blocked |= binary_dilation(region, STRUCT_26)  # no later lesion touches this one
        centroid = tuple(int(round(c)) for c in np.argwhere(lesion).mean(axis=0))
        records.append(PastedLesion(idx, donor_name, int(comp), round(volume, 1),
                                    round(margin, 2), centroid, round(shift, 3),
                                    round(contrast, 3)))
    return image, pasted, records


def components(mask: np.ndarray) -> np.ndarray:
    """26-connected components of a binary mask, labelled 1..N."""
    labels, _ = label(mask, structure=STRUCT_26)
    return labels.astype(np.int32)
