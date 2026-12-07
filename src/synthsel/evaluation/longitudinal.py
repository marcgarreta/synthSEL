"""Evaluation of synthetic longitudinal data.

Three questions, three groups of functions:

1. **Is the known change visible in the image?** (`measured_volume`, `jacobian_expansion`)
   The inserted per-lesion change is compared with the change measured independently on the
   images: a local intensity threshold (volumetric view) and the Jacobian determinant of a
   deformable registration baseline -> follow-up (the standard SEL measurement).
2. **Do synthetic lesions look like real ones?** (`lesion_profile`, `compare_distributions`)
   Per-lesion intensity descriptors of synthetic new lesions against real new lesions
   (ImaginEM label 2), compared as distributions.
3. **How well does the model reconstruct real tissue?** (`region_metrics`)
   Inpainting of held-out real lesions / healthy tissue, scored inside the inpainted region.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_gradient_magnitude

from synthsel.synthesis.copy_paste import STRUCT_26

# --- 1. known change against measured change ------------------------------------------------


def lesion_threshold(flair: np.ndarray, lesion: np.ndarray, brain: np.ndarray) -> float:
    """Midpoint between the lesion median and the median of a 2-4 voxel ring (FLAIR z-score)."""
    inner = binary_dilation(lesion, STRUCT_26, iterations=2)
    ring = binary_dilation(lesion, STRUCT_26, iterations=4) & ~inner & brain
    if not ring.any():
        ring = brain & ~lesion
    return 0.5 * (float(np.median(flair[lesion])) + float(np.median(flair[ring])))


def measured_volume(flair: np.ndarray, seed: np.ndarray, brain: np.ndarray, threshold: float,
                    search_voxels: int = 6) -> np.ndarray:
    """Hyperintense voxels connected to `seed`, within `search_voxels` of it.

    An independent, simple lesion measurement: what a threshold-based reader would call this
    lesion in the given image. Use the same threshold at both time points.
    """
    from scipy.ndimage import label

    zone = binary_dilation(seed, STRUCT_26, iterations=search_voxels) & brain
    hyper = (flair > threshold) & zone
    lab, _ = label(hyper, structure=STRUCT_26)
    keep = np.unique(lab[seed & hyper])
    keep = keep[keep > 0]
    return np.isin(lab, keep)


def jacobian_expansion(fixed: np.ndarray, moving: np.ndarray, lesion: np.ndarray,
                       spacing: tuple[float, ...], margin: int = 8, iterations: int = 60,
                       smoothing: float = 1.5) -> float:
    """Volume change (mm^3) of a lesion from the Jacobian of a deformable registration.

    Diffeomorphic demons registers the follow-up (`moving`) to the baseline (`fixed`) in a
    crop around the lesion. Integrating (J - 1) over the lesion gives its volume change, the
    measurement SEL studies use. Returns sum((J - 1) * voxel volume) over `lesion`.
    """
    import SimpleITK as sitk

    idx = np.argwhere(lesion)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, lesion.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))

    def img(a: np.ndarray) -> sitk.Image:
        im = sitk.GetImageFromArray(np.ascontiguousarray(a[sl].transpose(2, 1, 0), np.float32))
        im.SetSpacing(tuple(float(s) for s in spacing))
        return im

    f, m = img(fixed), img(moving)
    demons = sitk.DiffeomorphicDemonsRegistrationFilter()
    demons.SetNumberOfIterations(iterations)
    demons.SetStandardDeviations(smoothing)
    field = demons.Execute(f, m)
    jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
    jac = jac.transpose(2, 1, 0)
    return float(((jac - 1.0) * lesion[sl]).sum() * np.prod(spacing))


def change_agreement(inserted: np.ndarray, measured: np.ndarray) -> dict[str, float]:
    """Agreement between inserted and measured per-lesion volume change (mm^3).

    Pearson and Spearman correlation, slope of a fit through the origin (1 = unbiased),
    mean bias and Bland-Altman limits of agreement.
    """
    inserted, measured = np.asarray(inserted, float), np.asarray(measured, float)
    diff = measured - inserted
    out = {"n": float(len(inserted)),
           "bias_mm3": float(diff.mean()),
           "loa_low_mm3": float(diff.mean() - 1.96 * diff.std(ddof=1)) if len(diff) > 1 else 0.0,
           "loa_high_mm3": float(diff.mean() + 1.96 * diff.std(ddof=1)) if len(diff) > 1
           else 0.0,
           "slope": float((inserted @ measured) / max(inserted @ inserted, 1e-8))}
    if len(inserted) > 2 and inserted.std() > 0 and measured.std() > 0:
        out["pearson_r"] = float(stats.pearsonr(inserted, measured)[0])
        out["spearman_rho"] = float(stats.spearmanr(inserted, measured)[0])
    return out


def detection_table(inserted_change: np.ndarray, measured_change: np.ndarray,
                    volume_before: np.ndarray, rel_threshold: float = 0.1
                    ) -> dict[str, float]:
    """Sensitivity/specificity of calling a lesion "enlarging" when it grows by > threshold.

    Ground truth: the *inserted* change exceeds `rel_threshold` of the baseline volume (not
    the "grow" label: a sub-voxel growth rate can leave the binary mask unchanged). A lesion is
    called enlarging when its *measured* change exceeds the same threshold. Cohen's kappa is
    included.
    """
    truth = np.asarray(inserted_change) > rel_threshold * np.asarray(volume_before)
    called = np.asarray(measured_change) > rel_threshold * np.asarray(volume_before)
    tp, tn = float((truth & called).sum()), float((~truth & ~called).sum())
    fp, fn = float((~truth & called).sum()), float((truth & ~called).sum())
    n = tp + tn + fp + fn
    po = (tp + tn) / n if n else 0.0
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n**2 if n else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "kappa": (po - pe) / (1 - pe) if pe < 1 else float("nan")}


# --- 2. realism of lesions -----------------------------------------------------------------

PROFILE_KEYS = ("flair_contrast", "t1_contrast", "flair_cv", "edge_sharpness", "volume_mm3")


def lesion_profile(image: np.ndarray, lesion: np.ndarray, brain: np.ndarray,
                   spacing: tuple[float, ...]) -> dict[str, float]:
    """Intensity descriptors of one lesion in a (FLAIR, T1, ...) z-scored image.

    - contrast: lesion median minus the median of a 2-4 voxel ring, per channel;
    - flair_cv: robust spread inside the lesion (IQR / |median| of FLAIR), i.e. texture;
    - edge_sharpness: mean FLAIR gradient magnitude on the lesion border, divided by the
      FLAIR contrast (how abrupt the transition is, independent of contrast).
    """
    inner = binary_dilation(lesion, STRUCT_26, iterations=2)
    ring = binary_dilation(lesion, STRUCT_26, iterations=4) & ~inner & brain
    if not ring.any():
        ring = brain & ~lesion
    flair, t1 = image[0], image[1]
    fc = float(np.median(flair[lesion]) - np.median(flair[ring]))
    tc = float(np.median(t1[lesion]) - np.median(t1[ring]))
    q75, q25 = np.percentile(flair[lesion], [75, 25])
    border = binary_dilation(lesion, STRUCT_26) & ~lesion
    grad = gaussian_gradient_magnitude(flair, 0.7)
    return {"flair_contrast": fc, "t1_contrast": tc,
            "flair_cv": float((q75 - q25) / (abs(np.median(flair[lesion])) + 1e-6)),
            "edge_sharpness": float(grad[border].mean() / (abs(fc) + 1e-6)),
            "volume_mm3": float(lesion.sum() * np.prod(spacing))}


def compare_distributions(real: list[dict], synth: list[dict],
                          keys: tuple[str, ...] = PROFILE_KEYS) -> dict[str, dict]:
    """Per descriptor: medians, two-sample Kolmogorov-Smirnov and Wasserstein distance."""
    out = {}
    for k in keys:
        a = np.asarray([r[k] for r in real], float)
        b = np.asarray([s[k] for s in synth], float)
        if len(a) < 2 or len(b) < 2:
            continue
        ks = stats.ks_2samp(a, b)
        out[k] = {"real_median": float(np.median(a)), "synth_median": float(np.median(b)),
                  "ks": float(ks.statistic), "ks_p": float(ks.pvalue),
                  "wasserstein": float(stats.wasserstein_distance(a, b)),
                  "n_real": len(a), "n_synth": len(b)}
    return out


# --- 3. inpainting reconstruction ------------------------------------------------------------


def ssim3d(a: np.ndarray, b: np.ndarray, data_range: float, sigma: float = 1.5) -> np.ndarray:
    """Voxelwise SSIM map with a Gaussian window (Wang et al., 2004), 3D."""
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
    saa = gaussian_filter(a * a, sigma) - mu_a**2
    sbb = gaussian_filter(b * b, sigma) - mu_b**2
    sab = gaussian_filter(a * b, sigma) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (saa + sbb + c2))


def region_metrics(real: np.ndarray, pred: np.ndarray, region: np.ndarray) -> dict[str, float]:
    """MAE, PSNR and mean SSIM inside `region`, per channel (channels first, z-scored)."""
    out = {}
    for c in range(real.shape[0]):
        r, p = real[c].astype(np.float64), pred[c].astype(np.float64)
        rng = float(np.percentile(r[r != 0], 99.5) - np.percentile(r[r != 0], 0.5))
        err = r[region] - p[region]
        mse = float((err**2).mean())
        out[f"mae_c{c}"] = float(np.abs(err).mean())
        out[f"psnr_c{c}"] = float(10 * np.log10(rng**2 / max(mse, 1e-12)))
        out[f"ssim_c{c}"] = float(ssim3d(r, p, rng)[region].mean())
    return out


def axis_steps(img: np.ndarray, region: np.ndarray) -> dict[str, float]:
    """Mean absolute intensity step between neighbouring voxels along each axis (0, 1, 2).

    `in_a`: both voxels inside `region` (texture coherence along axis a); `bd_a`: one inside and
    one outside (the seam at the border of the region). A model that paints slice by slice along
    axis a leaves larger steps along a than real tissue has.
    """
    out = {}
    for a in range(3):
        d = np.abs(np.diff(img.astype(np.float64), axis=a))
        r0 = np.take(region, range(region.shape[a] - 1), axis=a)
        r1 = np.take(region, range(1, region.shape[a]), axis=a)
        both, border = r0 & r1, r0 ^ r1
        out[f"in_{a}"] = float(d[both].mean()) if both.any() else float("nan")
        out[f"bd_{a}"] = float(d[border].mean()) if border.any() else float("nan")
    return out


def coherence_metrics(real: np.ndarray, pred: np.ndarray, region: np.ndarray
                      ) -> dict[str, float]:
    """`axis_steps` of the prediction and of the real image in the same region, per channel.

    Keys `<stat>_c<c>` for the prediction and `real_<stat>_c<c>` for the real image, so the
    ratio prediction / real tells, per axis, whether the repainted tissue is as smooth inside
    and across its border as real tissue.
    """
    out = {}
    for c in range(real.shape[0]):
        for k, v in axis_steps(pred[c], region).items():
            out[f"{k}_c{c}"] = v
        for k, v in axis_steps(real[c], region).items():
            out[f"real_{k}_c{c}"] = v
    return out
