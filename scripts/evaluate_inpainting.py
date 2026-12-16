"""Inpainting accuracy on held-out patients: the model repaints real tissue it has not seen.

Regions are drawn exactly as in training (whole lesions, lesion rims, healthy blobs) from the
test split, and the model's output inside the region is compared with the real image. A naive
baseline fills the region with the median of the surrounding ring, plus the lesion contrast for
lesion voxels, so the numbers have a reference.

Lesion filling (painting healthy tissue, as for shrinkage) is compared in two ways:

- ``healthy`` regions have a known answer (the real tissue), so every filling method is compared
  with it: naive (ring median), heuristic (ring statistics plus smoothed noise, the renderer of
  `dynamics.render`), NiftySeg patch-based filling (Prados et al., 2016; first --fill-n regions,
  if `seg_FillLesions` is found) and the diffusion model.
- ``removal``: real lesions (the ``lesion`` regions) are filled with healthy tissue by the same
  four methods. There is no ground truth, so the residual contrast against the surrounding
  normal-appearing tissue (should be ~0) and the texture ratio (standard deviation inside over
  outside, should be ~1) are reported, with the contrast of the real lesion for reference.

    uv run --extra dl python -I scripts/evaluate_inpainting.py \
        --checkpoint runs/inpaint3d/last.pt --n 300 --out results/inpainting

Writes <out>/per_region.csv and <out>/summary.json, and <out>/examples.npz with --examples
crops (48^3, float16) per kind for figures: real, diffusion, naive, heuristic, niftyseg (NaN
when a method does not apply), region and lesion masks.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from synthsel.diffusion.inpaint import load_model
from synthsel.diffusion.patches import InpaintPatches, crop
from synthsel.dynamics.evolution import EvolutionStep
from synthsel.dynamics.render import render_step, ring
from synthsel.evaluation.longitudinal import coherence_metrics, region_metrics

METHODS = ("diffusion", "naive", "heuristic", "niftyseg")
CROP = 48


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


def heuristic_fill(image: np.ndarray, region: np.ndarray, other: np.ndarray, brain: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Heuristic renderer of shrinkage: `region` becomes normal-appearing tissue."""
    labels = other.astype(np.int32)
    step = EvolutionStep(labels, np.zeros_like(region), region, [])
    return render_step(image, labels, step, brain, rng)


def removal_metrics(img: np.ndarray, real: np.ndarray, region: np.ndarray,
                    healthy: np.ndarray) -> dict:
    """Residual contrast and texture ratio of a filled lesion against surrounding NAWM."""
    bg = ring(region, 1, 3) & healthy
    out = {}
    for c, ch in enumerate(("flair", "t1")):
        ref = img[c][bg] if bg.sum() >= 5 else real[c][healthy]
        out[f"residual_contrast_{ch}"] = float(np.median(img[c][region]) - np.median(ref))
        out[f"texture_ratio_{ch}"] = float(img[c][region].std() / (ref.std() + 1e-8))
        out[f"lesion_contrast_{ch}"] = float(np.median(real[c][region]) - np.median(ref))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=300, help="regions per kind")
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--kinds", nargs="+", default=["lesion", "rim", "healthy"],
                    choices=["lesion", "rim", "healthy", "random"],
                    help="region kinds; healthy only for scans without lesions (LEMON)")
    ap.add_argument("--flair-only", action="store_true",
                    help="hide T1 at inference (contrast dropout mode)")
    ap.add_argument("--resample", type=int, default=1,
                    help="RePaint resampling: repeat each sampling step this many times (1 = off)")
    ap.add_argument("--fill-n", type=int, default=100,
                    help="regions per kind filled with NiftySeg and lesions removed (0 = none)")
    ap.add_argument("--spacing", type=float, default=1.0, help="voxel size of the cache (mm)")
    ap.add_argument("--examples", type=int, default=6, help="example crops saved per kind")
    ap.add_argument("--rim-depth", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="shell depth range of the rim regions in mm (default: as in training, "
                         "0.8-2.5); e.g. 2.5 5 tests thicker growth than the model was trained on")
    ap.add_argument("--min-lesion-voxels", type=int, default=8,
                    help="smallest lesion a lesion-based region is drawn from (voxels); deep "
                         "shells need large lesions, e.g. 600 with --rim-depth 2.5 5")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results/inpainting"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    exe = None
    if args.fill_n:
        from synthsel.dynamics.published import find_fill_lesions, niftyseg_fill

        try:
            exe = find_fill_lesions()
        except FileNotFoundError:
            print("seg_FillLesions not found: NiftySeg filling skipped", flush=True)
    spacing = (args.spacing,) * 3

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    pairs = json.loads((args.cache / "splits.json").read_text())[args.split]
    rows, examples = [], []
    n_ex: dict[str, int] = {}
    gen = torch.Generator(device=device).manual_seed(0)
    rng = np.random.default_rng(0)

    def keep(kind, real, filled, reg, lm):
        """Store a 48^3 crop (float16) around the region for figures."""
        if n_ex.get(kind, 0) >= args.examples:
            return
        n_ex[kind] = n_ex.get(kind, 0) + 1
        cen = np.round(np.argwhere(reg).mean(0)).astype(int)
        nan = np.full_like(real, np.nan)
        examples.append({"kind": kind, "real": crop(real, cen, CROP),
                         **{m: crop(filled.get(m, nan), cen, CROP) for m in METHODS},
                         "region": crop(reg, cen, CROP), "lesion": crop(lm, cen, CROP)})

    for kind in args.kinds:
        ds = InpaintPatches(str(args.cache), pairs, size=cfg["patch"], samples_per_epoch=args.n,
                            kind_p={kind: 1.0}, seed=1, min_lesion_voxels=args.min_lesion_voxels,
                            rim={"depth": args.rim_depth} if args.rim_depth else None)
        torch.manual_seed(1)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
        item = 0
        for b in dl:
            x, r, les = b["image"].to(device), b["region"].to(device), b["lesion"].to(device)
            av = torch.ones(x.shape[0], x.shape[1], device=device)
            if args.flair_only:
                av[:, 1] = 0
            y = model.sample(x, r, les, av, steps=args.ddim_steps, resample=args.resample,
                             generator=gen).cpu().numpy()
            # removal: the same lesion regions painted as healthy tissue (lesion map empty)
            y_rm = None
            if kind == "lesion" and item < args.fill_n:
                y_rm = model.sample(x, r, torch.zeros_like(les), av, steps=args.ddim_steps,
                                    resample=args.resample, generator=gen).cpu().numpy()
            for i in range(x.shape[0]):
                real = b["image"][i].numpy()
                reg = b["region"][i, 0].numpy().astype(bool)
                lm = b["lesion"][i, 0].numpy().astype(bool)
                br = b["brain"][i, 0].numpy().astype(bool)
                other = b["lesions"][i, 0].numpy().astype(bool) & ~reg
                masked = real * ~reg
                filled = {"diffusion": y[i], "naive": naive_fill(masked, reg, lm, br, other)}
                if kind == "healthy":
                    filled["heuristic"] = heuristic_fill(masked, reg, other, br, rng)
                    if exe and item < args.fill_n:
                        filled["niftyseg"] = niftyseg_fill(masked, reg, br & ~reg & ~other,
                                                           spacing, exe)
                for m, img in filled.items():
                    rows.append({"kind": kind, "item": item, "method": m,
                                 "voxels": int(reg.sum()),
                                 "lesion_frac": float(lm.sum() / max(1, reg.sum())),
                                 **region_metrics(real, img, reg),
                                 **coherence_metrics(real, img, reg)})
                if i == 0:
                    keep(kind, real, filled, reg, lm)
                if y_rm is not None and item < args.fill_n:
                    healthy = br & ~reg & ~other
                    rm = {"diffusion": y_rm[i],
                          "naive": naive_fill(masked, reg, np.zeros_like(reg), br, other),
                          "heuristic": heuristic_fill(masked, reg, other, br, rng)}
                    if exe:
                        rm["niftyseg"] = niftyseg_fill(masked, reg, healthy, spacing, exe)
                    for m, img in rm.items():
                        rows.append({"kind": "removal", "item": item, "method": m,
                                     "voxels": int(reg.sum()),
                                     **removal_metrics(img, real, reg, healthy)})
                    if i == 0:
                        keep("removal", real, rm, reg, lm)
                item += 1
        print(f"{kind}: done", flush=True)

    with open(args.out / "per_region.csv", "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    summary["args"] = {k: str(v) for k, v in vars(args).items()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(args.out / "examples.npz",
                        kind=np.array([e["kind"] for e in examples]),
                        **{k: np.stack([e[k] for e in examples]).astype(np.float16)
                           for k in ("real", *METHODS)},
                        region=np.stack([e["region"] for e in examples]),
                        lesion=np.stack([e["lesion"] for e in examples]))
    print(json.dumps(summary, indent=1))


def summarise(rows: list[dict]) -> dict:
    """Median (IQR) per kind and method; healthy and removal also on the items all methods share."""
    def stats(vals):
        vals = np.asarray(vals, float)
        return {"median": float(np.median(vals)),
                "iqr": [float(np.percentile(vals, 25)), float(np.percentile(vals, 75))],
                "n": int(len(vals))}

    summary: dict = {}
    for kind in ("lesion", "rim", "healthy", "random", "removal"):
        kr = [r for r in rows if r["kind"] == kind]
        methods = [m for m in METHODS if any(r["method"] == m for r in kr)]
        shared = set.intersection(*[{r["item"] for r in kr if r["method"] == m}
                                    for m in methods]) if methods else set()
        for subset, name in ((None, ""), (shared, "_shared")):
            if subset is not None and (kind not in ("healthy", "removal") or len(methods) < 3):
                continue
            for m in methods:
                rr = [r for r in kr if r["method"] == m and (subset is None or r["item"] in subset)]
                keys = [k for k in rr[0] if k.startswith(
                    ("mae", "psnr", "ssim", "residual", "texture", "lesion_contrast"))]
                summary[f"{kind}{name}/{m}"] = {k: stats([r[k] for r in rr]) for k in keys}
    # random regions by layout: L empty (normal tissue against a lesion, as in shrinkage),
    # part of R (a lesion cut by R), or all of R
    groups = {"empty": lambda f: f == 0, "partial": lambda f: 0 < f < 1, "full": lambda f: f == 1}
    for g, test in groups.items():
        for m in METHODS:
            rr = [r for r in rows if r["kind"] == "random" and r["method"] == m
                  and test(r["lesion_frac"])]
            if rr:
                keys = [k for k in rr[0] if k.startswith(("mae", "psnr", "ssim"))]
                summary[f"random_{g}/{m}"] = {k: stats([r[k] for r in rr]) for k in keys}
    return summary


if __name__ == "__main__":
    main()
