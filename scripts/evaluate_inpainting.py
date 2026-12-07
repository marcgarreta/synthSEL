"""Inpainting accuracy on held-out patients: the model repaints real tissue it has not seen.

Regions are drawn exactly as in training (whole lesions, lesion rims, healthy blobs) from the
test split, and the model's output inside the region is compared with the real image. A naive
baseline fills the region with the median of the surrounding ring, plus the lesion contrast for
lesion voxels (what the heuristic renderer does), so the numbers have a reference.

    uv run --extra dl python -I scripts/evaluate_inpainting.py \
        --checkpoint runs/inpaint3d/last.pt --n 300 --out results/inpainting

Writes <out>/per_region.csv and <out>/summary.json, and <out>/examples.npz with a few patches
(real, model, baseline, masks) for figures.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from synthsel.diffusion.inpaint import load_model
from synthsel.diffusion.patches import InpaintPatches
from synthsel.dynamics.render import ring
from synthsel.evaluation.longitudinal import coherence_metrics, region_metrics


def naive_fill(image: np.ndarray, region: np.ndarray, lesion: np.ndarray, brain: np.ndarray
               ) -> np.ndarray:
    """Ring median for healthy voxels; ring median + lesion contrast of the patch for lesion."""
    out = image.copy()
    bg = ring(region, 1, 3) & brain & ~region
    les_ctx = lesion.any()
    for c in range(image.shape[0]):
        base = float(np.median(image[c][bg])) if bg.any() else 0.0
        out[c][region & ~lesion] = base
        if les_ctx:
            other = ring(region, 0, 3) & ~region & brain
            # contrast of visible lesion tissue next to the region (rim case), else default
            visible = other & (np.abs(image[c] - base) > 1.0)
            val = float(np.median(image[c][visible])) if visible.sum() >= 5 else \
                base + (2.0 if c == 0 else -1.0)
            out[c][lesion] = val
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=300, help="regions per kind")
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--flair-only", action="store_true",
                    help="hide T1 at inference (contrast dropout mode)")
    ap.add_argument("--resample", type=int, default=1,
                    help="RePaint resampling: repeat each sampling step this many times (1 = off)")
    ap.add_argument("--out", type=Path, default=Path("results/inpainting"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(args.checkpoint, device)
    pairs = json.loads((args.cache / "splits.json").read_text())[args.split]
    rows, examples = [], []
    gen = torch.Generator(device=device).manual_seed(0)
    for kind in ("lesion", "rim", "healthy"):
        ds = InpaintPatches(str(args.cache), pairs, size=cfg["patch"], samples_per_epoch=args.n,
                            kind_p={kind: 1.0}, seed=1)
        torch.manual_seed(1)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=8)
        for b in dl:
            x, r, les = b["image"].to(device), b["region"].to(device), b["lesion"].to(device)
            av = torch.ones(x.shape[0], x.shape[1], device=device)
            if args.flair_only:
                av[:, 1] = 0
            y = model.sample(x, r, les, av, steps=args.ddim_steps, resample=args.resample,
                             generator=gen).cpu().numpy()
            for i in range(x.shape[0]):
                real = b["image"][i].numpy()
                reg = b["region"][i, 0].numpy().astype(bool)
                lm = b["lesion"][i, 0].numpy().astype(bool)
                br = b["brain"][i, 0].numpy().astype(bool)
                naive = naive_fill(real * ~reg, reg, lm, br)
                rows.append({"kind": kind, "method": "diffusion", "voxels": int(reg.sum()),
                             **region_metrics(real, y[i], reg),
                             **coherence_metrics(real, y[i], reg)})
                rows.append({"kind": kind, "method": "naive", "voxels": int(reg.sum()),
                             **region_metrics(real, naive, reg),
                             **coherence_metrics(real, naive, reg)})
                if len(examples) < 24 and i == 0:
                    examples.append((kind, real, y[i], naive, reg, lm))
        print(f"{kind}: done", flush=True)

    with open(args.out / "per_region.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for kind in ("lesion", "rim", "healthy"):
        for method in ("diffusion", "naive"):
            rr = [r for r in rows if r["kind"] == kind and r["method"] == method]
            keys = [k for k in rr[0] if k.startswith(("mae", "psnr", "ssim"))]
            summary[f"{kind}/{method}"] = {k: {"median": float(np.median([r[k] for r in rr])),
                                               "iqr": [float(np.percentile([r[k] for r in rr], q))
                                                       for q in (25, 75)]} for k in keys}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(args.out / "examples.npz",
                        kind=np.array([e[0] for e in examples]),
                        real=np.stack([e[1] for e in examples]),
                        diffusion=np.stack([e[2] for e in examples]),
                        naive=np.stack([e[3] for e in examples]),
                        region=np.stack([e[4] for e in examples]),
                        lesion=np.stack([e[5] for e in examples]))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
