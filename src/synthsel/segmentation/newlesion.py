"""New-lesion segmentation: the downstream test of the synthetic follow-ups.

Task (the tutor's set-up: FLAIR as input, the known lesion mask as gold-standard label):

    input   baseline FLAIR and follow-up FLAIR of one patient, z-scored inside the brain
    label   voxels of lesions that are new at follow-up

The same 3D U-Net is trained on real ImaginEM pairs (label 2 = new lesion) or on synthetic
follow-ups (a real baseline with known inserted lesions), and always tested on real pairs. If
synthetic data is realistic, a model trained on it should find real new lesions.

Cases share one on-disk format, whatever their source (`write_case`, `load_case`)::

    <root>/<case>/image.npy   float16 (2, X, Y, Z): FLAIR t0, FLAIR t1 (0 outside the brain)
    <root>/<case>/label.npy   uint8 (X, Y, Z): 1 = new lesion
    <root>/<case>/meta.json   source, spacing, centres of the new lesions (patch sampling)

The cross-sectional test (docs/design_cross_sectional.md) reuses the same model, training and
metrics on one scan: `write_scan_case` stores image (1, X, Y, Z) = FLAIR, label = all lesions,
and their centres under `lesion_centres`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label as cc_label
from scipy.ndimage import shift as nd_shift
from torch.utils.data import Dataset

from synthsel.diffusion.patches import crop
from synthsel.synthesis.copy_paste import STRUCT_26

# --- cases on disk --------------------------------------------------------------------------


@dataclass
class Case:
    name: str
    image: np.ndarray  # (2, X, Y, Z) float16
    label: np.ndarray  # (X, Y, Z) uint8
    meta: dict

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(self.meta["spacing"])


def lesion_centres(mask: np.ndarray) -> list[list[int]]:
    """One voxel inside each 26-connected component of `mask` (its middle voxel in scan order)."""
    lab, n = cc_label(mask, structure=STRUCT_26)
    out = []
    for lid in range(1, n + 1):
        idx = np.argwhere(lab == lid)
        out.append([int(v) for v in idx[len(idx) // 2]])
    return out


def write_case(root: str | Path, name: str, flair_t0: np.ndarray, flair_t1: np.ndarray,
               label: np.ndarray, spacing: tuple[float, ...], source: str,
               extra: dict | None = None) -> Path:
    """Write one case (see module docstring). Returns its folder."""
    if not (flair_t0.shape == flair_t1.shape == label.shape):
        raise ValueError("t0, t1 and label must share one grid")
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", np.stack([flair_t0, flair_t1]).astype(np.float16))
    np.save(out / "label.npy", (label > 0).astype(np.uint8))
    meta = {"case": name, "source": source, "spacing": [float(s) for s in spacing],
            "shape": list(label.shape), "new_lesions": lesion_centres(label > 0), **(extra or {})}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def write_scan_case(root: str | Path, name: str, flair: np.ndarray, label: np.ndarray,
                    spacing: tuple[float, ...], source: str, extra: dict | None = None) -> Path:
    """Write one cross-sectional case: image (1, X, Y, Z) FLAIR, label = all lesions."""
    if flair.shape != label.shape:
        raise ValueError("FLAIR and label must share one grid")
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", flair[None].astype(np.float16))
    np.save(out / "label.npy", (label > 0).astype(np.uint8))
    meta = {"case": name, "source": source, "spacing": [float(s) for s in spacing],
            "shape": list(label.shape), "lesion_centres": lesion_centres(label > 0),
            **(extra or {})}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def load_case(folder: str | Path, mmap: bool = True) -> Case:
    folder = Path(folder)
    mode = "r" if mmap else None
    return Case(folder.name, np.load(folder / "image.npy", mmap_mode=mode),
                np.load(folder / "label.npy", mmap_mode=mode),
                json.loads((folder / "meta.json").read_text()))


def list_cases(root: str | Path) -> list[Path]:
    """Case folders under `root`, sorted."""
    return sorted(p for p in Path(root).iterdir() if (p / "meta.json").exists())


def subset_by_patient(cases: list[Path], fraction: float, seed: int = 0) -> list[Path]:
    """A `fraction` of the patients (all their pairs), for the low-data arms.

    ImaginEM case names are `<COHORT>_<patient>_<NN>`; the patient is the name without the
    last part, so pairs of one patient stay together.
    """
    if fraction >= 1.0:
        return list(cases)
    patients = sorted({c.name.rsplit("_", 1)[0] for c in cases})
    rng = np.random.default_rng(seed)
    keep = set(rng.permutation(patients)[: max(1, int(round(fraction * len(patients))))])
    return [c for c in cases if c.name.rsplit("_", 1)[0] in keep]


# --- training patches -----------------------------------------------------------------------


def _bias_field(shape: tuple[int, ...], rng: np.random.Generator, strength: float
                ) -> np.ndarray:
    """Smooth multiplicative field exp(f), f from a 4x4x4 random grid, |f| about `strength`."""
    from scipy.ndimage import zoom

    coarse = rng.normal(0.0, strength, (4, 4, 4))
    f = zoom(coarse, [s / 4 for s in shape], order=1)
    return np.exp(f[: shape[0], : shape[1], : shape[2]])


def rescan_augment(image: np.ndarray, label: np.ndarray, rng: np.random.Generator,
                   max_shift: float = 1.0, scale: float = 0.1, offset: float = 0.1,
                   max_noise: float = 0.15, max_bias: float = 0.1, max_blur: float = 0.7
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Make the two time points differ the way two real scans do.

    A synthetic follow-up is the baseline plus the inserted lesions, voxel for voxel, so
    without this a model could learn "any difference is a new lesion". Applied to every
    training patch, real or synthetic, so all arms see the same augmentation. Per time point,
    inside the brain: intensity scale and offset, a smooth bias field, a slight blur of one
    of the two, and noise. The follow-up (and its label) is shifted by up to `max_shift`
    voxels to mimic residual misregistration. Random flips act on both time points together.
    The defaults bring the mean |t1 - t0| outside lesions of a synthetic pair to about that
    of a real ImaginEM pair (about 0.3 z-score units).
    """
    from scipy.ndimage import gaussian_filter

    image = image.copy()
    brain = image != 0
    blurred = int(rng.integers(image.shape[0]))
    for c in range(image.shape[0]):
        x = image[c]
        if c == blurred:
            x = gaussian_filter(x, rng.uniform(0.0, max_blur))
        x = x * _bias_field(x.shape, rng, rng.uniform(0.0, max_bias))
        a = 1.0 + rng.uniform(-scale, scale)
        b = rng.uniform(-offset, offset)
        noise = rng.normal(0.0, rng.uniform(0.0, max_noise), x.shape)
        image[c] = np.where(brain[c], x * a + b + noise, 0.0)
    if max_shift > 0 and image.shape[0] > 1:  # misregistration only between time points
        d = rng.uniform(-max_shift, max_shift, 3)
        image[1] = nd_shift(image[1], d, order=1, mode="constant", cval=0.0)
        label = nd_shift(label.astype(np.float32), d, order=1, mode="constant") > 0.5
    for ax in range(3):
        if rng.uniform() < 0.5:
            image = np.flip(image, axis=ax + 1)
            label = np.flip(label, axis=ax)
    return np.ascontiguousarray(image), np.ascontiguousarray(label)


class NewLesionPatches(Dataset):
    """Random training patches; `len` is nominal, sampling is random.

    With probability `p_pos` the patch is centred (with jitter) on a new lesion of the case,
    otherwise on a random brain voxel, so the model also sees plenty of lesion-free tissue
    (and old lesions, which must not be called new).
    """

    def __init__(self, cases: list[str | Path], size: int = 96, samples: int = 10_000,
                 p_pos: float = 0.5, augment: bool = True, seed: int = 0):
        self.cases = [Path(c) for c in cases]
        if not self.cases:
            raise ValueError("no cases")
        self.size, self.n, self.p_pos, self.augment, self.seed = size, samples, p_pos, augment, seed
        self._open: dict[Path, Case] = {}

    def __len__(self) -> int:
        return self.n

    def case(self, folder: Path) -> Case:
        if folder not in self._open:  # memory-mapped, opened once per worker
            self._open[folder] = load_case(folder)
        return self._open[folder]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng((self.seed, idx, int(torch.randint(1 << 30, ()))))
        case = self.case(self.cases[rng.integers(len(self.cases))])
        centres = case.meta.get("lesion_centres", case.meta.get("new_lesions", []))
        if centres and rng.uniform() < self.p_pos:
            centre = np.asarray(centres[rng.integers(len(centres))])
            centre = centre + rng.integers(-self.size // 4, self.size // 4 + 1, 3)
        else:
            centre = self._brain_voxel(case, rng)
        image = crop(np.asarray(case.image, np.float32), centre, self.size)
        label = crop(np.asarray(case.label), centre, self.size) > 0
        if self.augment:
            image, label = rescan_augment(image, label, rng)
        return {"image": torch.from_numpy(image.astype(np.float32)),
                "label": torch.from_numpy(label[None].astype(np.float32))}

    @staticmethod
    def _brain_voxel(case: Case, rng: np.random.Generator) -> np.ndarray:
        sub = np.argwhere(np.asarray(case.image[0, ::4, ::4, ::4]) != 0)
        if len(sub) == 0:
            return np.asarray(case.label.shape) // 2
        return sub[rng.integers(len(sub))] * 4 + rng.integers(0, 4, 3)


# --- model and inference ----------------------------------------------------------------------


def build_unet(features: tuple[int, ...] = (32, 32, 64, 128, 256, 32), in_channels: int = 2
               ) -> torch.nn.Module:
    """MONAI BasicUNet, 1 output logit. 2 input channels (FLAIR t0, t1) for new lesions,
    1 (FLAIR) for the cross-sectional test."""
    from monai.networks.nets import BasicUNet

    return BasicUNet(spatial_dims=3, in_channels=in_channels, out_channels=1,
                     features=tuple(features))


@torch.no_grad()
def predict(model: torch.nn.Module, image: np.ndarray, size: int = 96, overlap: float = 0.5,
            device: str = "cuda", batch: int = 4, bf16: bool = True) -> np.ndarray:
    """New-lesion probability for a whole case (2, X, Y, Z), by Gaussian-weighted sliding window."""
    from monai.inferers import sliding_window_inference

    x = torch.from_numpy(np.asarray(image, np.float32))[None].to(device)
    with torch.autocast(device if device != "mps" else "cpu", torch.bfloat16,
                        enabled=bf16 and device == "cuda"):
        logits = sliding_window_inference(x, (size,) * 3, batch, model, overlap=overlap,
                                          mode="gaussian")
    prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    prob[np.asarray(image[0]) == 0] = 0.0  # nothing outside the brain
    return prob


def postprocess(prob: np.ndarray, threshold: float = 0.5, min_voxels: int = 3) -> np.ndarray:
    """Binary prediction without components smaller than `min_voxels`."""
    pred = prob >= threshold
    lab, n = cc_label(pred, structure=STRUCT_26)
    if n == 0:
        return pred
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    return keep[lab]


# --- metrics -----------------------------------------------------------------------------


def _ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


def _detected(lab: np.ndarray, n: int, other: np.ndarray, min_overlap: float) -> int:
    """Components of `lab` whose overlap with `other` exceeds `min_overlap` of their size.

    min_overlap = 0 means any touching voxel counts.
    """
    if n == 0:
        return 0
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    hit = np.bincount(lab[other], minlength=n + 1)[1:]
    return int(((hit > 0) & (hit > min_overlap * size)).sum())


def lesion_metrics(pred: np.ndarray, gt: np.ndarray,
                   spacing: tuple[float, ...] = (1.0, 1.0, 1.0),
                   min_overlap: float = 0.0) -> dict[str, float]:
    """Voxel overlap, volume and lesion-wise detection, as in the MSSEG-2 / ISBI-2015 challenges.

    A ground-truth lesion is detected if the prediction covers more than `min_overlap` of its
    voxels (0 = any touching voxel); a predicted lesion is a true positive under the same rule
    against the ground truth, otherwise a false positive. Lesions are 26-connected.

    Voxel level: Dice, PPV (precision) and TPR (sensitivity); volume difference is
    |V_pred - V_gt| / V_gt (ISBI 2015); volumes are in mm^3 using `spacing`. Lesion level:
    sensitivity (LTPR), precision (1 - LFPR) and F1. Ratios are NaN when undefined (nothing to
    find / nothing found); the counts are always given so results can be pooled over cases.
    """
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = int((pred & gt).sum())
    n_p, n_g = int(pred.sum()), int(gt.sum())
    voxel_mm3 = float(np.prod(spacing))
    glab, n_gt = cc_label(gt, structure=STRUCT_26)
    plab, n_pred = cc_label(pred, structure=STRUCT_26)
    tp_gt = _detected(glab, n_gt, pred, min_overlap)
    tp_pred = _detected(plab, n_pred, gt, min_overlap)
    fp = n_pred - tp_pred
    sens = _ratio(tp_gt, n_gt)
    prec = _ratio(tp_pred, n_pred)
    if n_gt and n_pred and (sens + prec) > 0:
        f1 = 2 * sens * prec / (sens + prec)
    elif n_gt or n_pred:
        f1 = 0.0
    else:
        f1 = float("nan")
    return {"dice": _ratio(2 * inter, n_p + n_g),
            "voxel_ppv": _ratio(inter, n_p), "voxel_tpr": _ratio(inter, n_g),
            "volume_difference": _ratio(abs(n_p - n_g), n_g),
            "lesion_sensitivity": sens, "lesion_precision": prec, "lesion_f1": f1,
            "n_gt": float(n_gt), "n_pred": float(n_pred), "tp_gt": float(tp_gt),
            "tp_pred": float(tp_pred), "fp": float(fp),
            "gt_voxels": float(n_g), "pred_voxels": float(n_p),
            "gt_volume_mm3": n_g * voxel_mm3, "pred_volume_mm3": n_p * voxel_mm3}


PER_CASE_KEYS = ("dice", "voxel_ppv", "voxel_tpr", "volume_difference", "lesion_sensitivity",
                 "lesion_precision", "lesion_f1", "fp")


def summarise(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean and median of the per-case metrics, plus detection pooled over all cases.

    Cases without ground-truth lesions (no new lesion at follow-up) have no Dice or
    sensitivity; their false positives are summarised separately (`fp_empty_*`), as in MSSEG-2.
    """
    out: dict[str, float] = {"cases": float(len(rows))}
    for k in PER_CASE_KEYS:
        v = np.array([r.get(k, float("nan")) for r in rows], float)
        v = v[~np.isnan(v)]
        out[f"{k}_mean"] = float(v.mean()) if len(v) else float("nan")
        out[f"{k}_median"] = float(np.median(v)) if len(v) else float("nan")
    n_gt = sum(r["n_gt"] for r in rows)
    n_pred = sum(r["n_pred"] for r in rows)
    sens = sum(r["tp_gt"] for r in rows) / n_gt if n_gt else float("nan")
    prec = sum(r["tp_pred"] for r in rows) / n_pred if n_pred else float("nan")
    if np.isnan(sens) or np.isnan(prec):
        f1 = float("nan")
    else:
        f1 = 2 * sens * prec / (sens + prec) if (sens + prec) > 0 else 0.0
    empty = [r for r in rows if r["n_gt"] == 0]
    out.update({"pooled_sensitivity": sens, "pooled_precision": prec, "pooled_f1": f1,
                "pooled_n_gt": n_gt, "pooled_n_pred": n_pred,
                "fp_empty_cases": float(len(empty)),
                "fp_empty_mean": float(np.mean([r["fp"] for r in empty])) if empty
                else float("nan"),
                "fp_empty_any": float(np.mean([r["fp"] > 0 for r in empty])) if empty
                else float("nan")})
    return out
