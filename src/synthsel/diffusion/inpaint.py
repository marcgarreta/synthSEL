"""Apply a trained inpainting model to whole volumes: render an evolution step into an image.

Each connected group of changed voxels (a grown rim, a new lesion, an eroded rim) is inpainted
in its own patch centred on it. Groups larger than the patch are split by the patch grid.
Only the changed voxels are written, so stable tissue and stable lesions are identical to the
previous time point (temporal coherence by construction).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from synthsel.diffusion.ddpm import InpaintDiffusion, build_from_config
from synthsel.diffusion.patches import crop
from synthsel.dynamics.evolution import EvolutionStep, components


def load_model(checkpoint: str | Path, device: str = "cuda", use_ema: bool = True
               ) -> tuple[InpaintDiffusion, dict]:
    """Model and its training config from a checkpoint written by `scripts/training/train_inpainting.py`."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_from_config(cfg)
    model.load_state_dict(ck["ema" if use_ema and "ema" in ck else "model"])
    return model.to(device).eval(), cfg


def _paste(out: np.ndarray, patch: np.ndarray, region: np.ndarray, centre: np.ndarray,
           size: int) -> None:
    """Write the region voxels of a patch back into the volume (voxels off the volume dropped)."""
    idx = np.argwhere(region)
    g = idx + (centre - size // 2)
    ok = np.all((g >= 0) & (g < out.shape[1:]), axis=1)
    idx, g = idx[ok], g[ok]
    out[:, g[:, 0], g[:, 1], g[:, 2]] = patch[:, idx[:, 0], idx[:, 1], idx[:, 2]]


def _sub_mask(shape: tuple[int, ...], voxels: np.ndarray) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = True
    return m


@torch.no_grad()
def inpaint_regions(model: InpaintDiffusion, image: np.ndarray, region: np.ndarray,
                    lesion: np.ndarray, size: int, steps: int = 100, eta: float = 0.0,
                    batch: int = 4, seed: int = 0, device: str = "cuda",
                    available: tuple[bool, ...] | None = None,
                    resample: int = 1) -> np.ndarray:
    """Inpaint every connected component of `region` (bool) in `image` (C, X, Y, Z).

    `resample` > 1 repeats each denoising step with RePaint resampling (`InpaintDiffusion.sample`).

    `lesion` marks which voxels of the region must be lesion. `available` gives the input
    contrasts (default: all), e.g. (True, False) for FLAIR only. Components are processed in
    batches of `batch` patches; overlapping patches are handled sequentially (later batches see
    the result of earlier ones).
    """
    out = image.copy()
    comps = components(region)
    jobs = []  # (patch centre, voxel indices of the part of a component it inpaints)
    step = (3 * size) // 4  # components larger than 3/4 of the patch are split on a grid
    for lid in range(1, comps.max() + 1):
        idx = np.argwhere(comps == lid)
        if len(idx) == 0:
            continue
        cell = (idx - idx.min(0)) // step
        keys = np.unique(cell, axis=0)
        for key in keys:
            part = idx[np.all(cell == key, axis=1)]
            jobs.append((part.mean(0).round().astype(int), part))
    gen = torch.Generator(device=device).manual_seed(seed)
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        imgs, regs, les = [], [], []
        for cen, part in chunk:
            imgs.append(crop(out, cen, size))
            r = crop(_sub_mask(region.shape, part), cen, size)
            regs.append(r[None])
            les.append((crop(lesion, cen, size) & r)[None])
        x = torch.from_numpy(np.stack(imgs)).float().to(device)
        r = torch.from_numpy(np.stack(regs)).float().to(device)
        lmask = torch.from_numpy(np.stack(les)).float().to(device)
        av = None if available is None else torch.tensor(
            [list(available)] * x.shape[0], dtype=torch.float32, device=device)
        y = model.sample(x, r, lmask, av, steps=steps, eta=eta, generator=gen,
                         resample=resample).cpu().numpy()
        for (cen, _), patch, reg in zip(chunk, y, regs, strict=True):
            _paste(out, patch, reg[0].astype(bool), cen, size)
    return out


def render_step_diffusion(model: InpaintDiffusion, image: np.ndarray, step: EvolutionStep,
                          brain: np.ndarray, size: int, new_margin: int = 1, **kw) -> np.ndarray:
    """Render one evolution step: paint to-lesion voxels as lesion, to-healthy as healthy.

    New lesions get a `new_margin`-voxel ring of healthy tissue in R (L = the lesion only), as
    in the ``lesion`` training regions, so the model blends their border. Grown and eroded rims
    are painted exactly, as in the ``rim`` training regions.
    """
    from scipy.ndimage import binary_dilation

    from synthsel.synthesis.copy_paste import STRUCT_26

    new_ids = [c.lesion for c in step.changes if c.kind == "new"]
    new = np.isin(step.labels, new_ids) if new_ids else np.zeros_like(brain)
    margin = np.zeros_like(brain)
    if new.any() and new_margin > 0:
        margin = binary_dilation(new, STRUCT_26, iterations=new_margin) & (step.labels == 0)
    region = (step.to_lesion | step.to_healthy | margin) & brain
    lesion = step.to_lesion & brain
    out = inpaint_regions(model, image, region, lesion, size, **kw)
    out[:, ~brain] = 0
    return out
