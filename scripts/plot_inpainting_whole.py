"""Whole-slice examples of diffusion inpainting on held-out ImaginEM patients.

Figure 1 (`<out>_examples`): for the first N test patients (different patients, in the order of
splits.json), the baseline lesion whose volume is closest to the patient's median lesion volume
(40-400 voxels) is blanked with a 2-voxel margin (region R) and repainted by the model in the
full volume. Rows are patients; columns: real FLAIR (R outlined), input with R blanked, naive
fill, diffusion (lesion, L = the lesion), diffusion (lesion removed, L empty). Every column shows
the same whole axial slice; the number under a repainted image is the FLAIR MAE inside R.

Figure 2 (`<out>_process`): the first patient, the model's estimate of the clean image at several
DDIM steps (noise at step 1, final result at step N), as whole slices (top) and zoomed on R
(bottom). Outside R the known image is kept at every step.

    uv run --extra dl --extra viz python -I scripts/plot_inpainting_whole.py \
        --cache data/interim/imaginem_cache --checkpoint runs/inpaint3d/step_120000.pt \
        --out figures/inpainting_whole
"""

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import binary_dilation

from synthsel.data.imaginem import load_cached
from synthsel.diffusion.ddpm import SCHEDULE
from synthsel.diffusion.inpaint import inpaint_regions, load_model
from synthsel.diffusion.patches import TIMEPOINTS, crop
from synthsel.dynamics.evolution import components
from synthsel.synthesis.copy_paste import STRUCT_26

RCOL = "#e41a1c"
HERE = Path(__file__).resolve().parent


def naive_fill_fn():
    spec = importlib.util.spec_from_file_location("evaluate_inpainting",
                                                  HERE / "evaluate_inpainting.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.naive_fill


def pick_lesion(seg: np.ndarray) -> np.ndarray | None:
    """Baseline lesion (label 1) of 40-400 voxels closest to the median lesion volume."""
    comps = components(seg == 1)
    sizes = np.bincount(comps.ravel())[1:]
    ok = [i + 1 for i, s in enumerate(sizes) if 40 <= s <= 400]
    if not ok:
        return None
    med = np.median(sizes)
    best = min(ok, key=lambda i: abs(sizes[i - 1] - med))
    return comps == best


@torch.no_grad()
def sample_trace(model, image, region, lesion, steps, keep, device, seed=0):
    """`InpaintDiffusion.sample` (batch of one) that also returns the estimate of the clean image
    (x0 from the predicted v) at the 0-based DDIM steps in `keep`."""
    from monai.networks.schedulers import DDIMScheduler

    x_in = torch.from_numpy(image[None]).float().to(device)
    r = torch.from_numpy(region[None, None].astype(np.float32)).to(device)
    le = torch.from_numpy(lesion[None, None].astype(np.float32)).to(device)
    av = torch.ones(1, model.C, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    sched = DDIMScheduler(num_train_timesteps=model.T, **SCHEDULE)
    sched.set_timesteps(steps, device=device)
    acp = sched.alphas_cumprod.to(device)
    cond = model.condition(x_in, r, le, av)
    x = torch.randn(x_in.shape, device=device, generator=g)
    ts = list(sched.timesteps)
    trace = {}
    for i, t in enumerate(ts):
        tb = torch.full((1,), int(t), device=device, dtype=torch.long)
        v = model.net(torch.cat([x, cond], 1), tb)
        if i in keep:
            a = acp[int(t)]
            x0 = a.sqrt() * x - (1 - a).sqrt() * v
            trace[i] = (r * x0 + (1 - r) * x_in)[0].cpu().numpy()
        x, _ = sched.step(v, int(t), x, eta=0.0, generator=g)
        if i < len(ts) - 1:
            tn = torch.full((1,), int(ts[i + 1]), device=device, dtype=torch.long)
            noise = torch.randn(x_in.shape, device=device, generator=g)
            x = r * x + (1 - r) * sched.add_noise(x_in, noise, tn)
    final = (r * x + (1 - r) * x_in)[0].cpu().numpy()
    return trace, final


def window(img, brain2d):
    return np.percentile(img[brain2d], [1, 99.7])


def show(ax, sl, lim, region=None, extent=None):
    ax.imshow(np.rot90(sl), cmap="gray", vmin=lim[0], vmax=lim[1], interpolation="nearest")
    if region is not None and region.any():
        ax.contour(np.rot90(region.astype(float)), levels=[0.5], colors=RCOL, linewidths=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("figures/inpainting_whole"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    size = cfg["patch"]
    naive_fill = naive_fill_fn()
    names = json.loads((args.cache / "splits.json").read_text())["test"]

    cases, seen = [], set()
    for name in names:
        patient = name.rsplit("_", 1)[0]
        if patient in seen:
            continue
        pair = load_cached(args.cache, name)
        seg = np.asarray(pair.seg)
        les = pick_lesion(seg)
        if les is None:
            continue
        seen.add(patient)
        image = np.asarray(pair.image[list(TIMEPOINTS["baseline"])], np.float32)
        brain = image[0] != 0
        region = binary_dilation(les, STRUCT_26, iterations=2) & brain
        other = (seg == 1) & ~region
        cen = np.round(np.argwhere(region).mean(0)).astype(int)
        cases.append(dict(name=name, image=image, brain=brain, les=les, region=region,
                          other=other, cen=cen))
        if len(cases) == args.n:
            break

    rows = []
    for c in cases:
        masked = c["image"] * ~c["region"]
        les_in = c["les"] & c["region"]
        out = {}
        out["naive"] = naive_fill(masked, c["region"], les_in, c["brain"], c["other"])
        out["diff"] = inpaint_regions(model, masked, c["region"], les_in, size,
                                      steps=args.steps, device=device)
        out["remove"] = inpaint_regions(model, masked, c["region"], np.zeros_like(les_in), size,
                                        steps=args.steps, device=device)
        for k in out:
            out[k][:, ~c["brain"]] = 0
        z = int(c["cen"][2])
        mae = {k: float(np.abs(out[k][0] - c["image"][0])[c["region"]].mean())
               for k in ("naive", "diff")}
        print(c["name"], "z", z, "region voxels", int(c["region"].sum()), "MAE", mae, flush=True)
        rows.append((c, masked, out, z, mae))

    # ------------------------------------------------------------------ figure 1
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    cols = ["Real FLAIR\n(region R outlined)", "Input\n(R blanked)", "Naive fill",
            "Diffusion\n(painted as lesion)", "Diffusion\n(lesion removed)"]
    fig, axes = plt.subplots(len(rows), 5, figsize=(7.2, 1.45 * len(rows) + 0.5))
    axes = np.atleast_2d(axes)
    for i, (c, masked, out, z, mae) in enumerate(rows):
        br2 = c["brain"][:, :, z]
        xs, ys = np.where(br2)
        box = (slice(max(xs.min() - 4, 0), xs.max() + 5), slice(max(ys.min() - 4, 0), ys.max() + 5))
        lim = window(c["image"][0][:, :, z], br2)
        reg2 = c["region"][:, :, z]
        imgs = [c["image"][0], masked[0], out["naive"][0], out["diff"][0], out["remove"][0]]
        for j, img in enumerate(imgs):
            show(axes[i, j], img[:, :, z][box], lim, reg2[box] if j in (0, 2, 3, 4) else None)
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=6.6, pad=3)
        for j, k in ((2, "naive"), (3, "diff")):
            axes[i, j].set_xlabel(f"MAE {mae[k]:.2f}", fontsize=6.2, labelpad=2)
        axes[i, 0].set_ylabel(c["name"].replace("_", " "), fontsize=6.2)
    fig.tight_layout(pad=0.4, w_pad=0.2, h_pad=0.4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}_examples.{ext}", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------ figure 2
    c, masked, _, z, _ = rows[0]
    keep = [0, args.steps // 10, args.steps // 4, args.steps // 2, 3 * args.steps // 4]
    centre = c["cen"]
    lo = centre - size // 2
    patch_img = crop(masked, centre, size)
    patch_reg = crop(c["region"], centre, size)
    patch_les = crop(c["les"] & c["region"], centre, size)
    trace, final = sample_trace(model, patch_img, patch_reg, patch_les, args.steps, set(keep),
                                device)

    def to_full(p):
        full = masked.copy()
        ps = tuple(slice(max(-a, 0), size - max(a + size - n, 0))
                   for a, n in zip(lo, masked.shape[1:], strict=True))
        sl = tuple(slice(max(a, 0), min(a + size, n))
                   for a, n in zip(lo, masked.shape[1:], strict=True))
        full[(slice(None), *sl)] = p[(slice(None), *ps)]
        full[:, ~c["brain"]] = 0
        return full

    frames = [("Input\n(noise in R)", masked)]
    for k in keep:
        frames.append((f"Estimate,\nstep {k + 1}/{args.steps}", to_full(trace[k])))
    frames.append((f"Result,\nstep {args.steps}", to_full(final)))
    frames.append(("Real", c["image"]))
    br2 = c["brain"][:, :, z]
    xs, ys = np.where(br2)
    box = (slice(max(xs.min() - 4, 0), xs.max() + 5), slice(max(ys.min() - 4, 0), ys.max() + 5))
    lim = window(c["image"][0][:, :, z], br2)
    reg2 = c["region"][:, :, z]
    r_xy = np.argwhere(c["region"][:, :, z])
    zc = r_xy.mean(0).round().astype(int)
    half = 24
    zb = (slice(max(zc[0] - half, 0), zc[0] + half), slice(max(zc[1] - half, 0), zc[1] + half))
    fig, axes = plt.subplots(2, len(frames), figsize=(7.2, 2.5))
    for j, (title, vol) in enumerate(frames):
        img = vol[0][:, :, z]
        show(axes[0, j], img[box], lim, reg2[box] if j else None)
        show(axes[1, j], img[zb], lim, reg2[zb] if j else None)
        axes[0, j].set_title(title, fontsize=6.4, pad=3)
    fig.tight_layout(pad=0.4, w_pad=0.2, h_pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}_process.{ext}", dpi=300)
    plt.close(fig)
    print("saved", f"{args.out}_examples", f"{args.out}_process")


if __name__ == "__main__":
    main()
