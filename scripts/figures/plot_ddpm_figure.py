"""Illustration of the diffusion process with the trained model (Materials and methods, DDPM).

One real 96^3 patch (a held-out ImaginEM lesion with its margin as region R). Top row, forward
process: the clean patch x_0 noised with the model's cosine schedule at several timesteps t
(Equation of x_t). Bottom row, reverse process of the inpainting model: the image fed to the
network at the DDIM steps shown, in which the voxels outside R are the known image noised to the
same level and R starts as pure noise, ending in the repainted patch. Axial slice through R,
FLAIR, one fixed window.

    uv run --extra dl --extra viz python -I scripts/figures/plot_ddpm_figure.py \
        --cache data/interim/imaginem_cache --checkpoint runs/inpaint3d/step_120000.pt \
        --out figures/ddpm_process
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch
from monai.networks.schedulers import DDIMScheduler
from scipy.ndimage import binary_dilation

from synthsel.data.imaginem import load_cached
from synthsel.diffusion.ddpm import SCHEDULE
from synthsel.diffusion.inpaint import load_model
from synthsel.diffusion.patches import TIMEPOINTS, crop
from synthsel.dynamics.evolution import components
from synthsel.synthesis.copy_paste import STRUCT_26


@torch.no_grad()
def reverse_inputs(model, image, region, lesion, steps, keep, device, seed=0):
    x_in = torch.from_numpy(image[None]).float().to(device)
    r = torch.from_numpy(region[None, None].astype(np.float32)).to(device)
    le = torch.from_numpy(lesion[None, None].astype(np.float32)).to(device)
    av = torch.ones(1, model.C, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    sched = DDIMScheduler(num_train_timesteps=model.T, **SCHEDULE)
    sched.set_timesteps(steps, device=device)
    cond = model.condition(x_in, r, le, av)
    x = torch.randn(x_in.shape, device=device, generator=g)
    ts = list(sched.timesteps)
    seen = {}
    for i, t in enumerate(ts):
        tb = torch.full((1,), int(t), device=device, dtype=torch.long)
        if i in keep:
            seen[i] = (int(t), x[0].cpu().numpy())
        v = model.net(torch.cat([x, cond], 1), tb)
        x, _ = sched.step(v, int(t), x, eta=0.0, generator=g)
        if i < len(ts) - 1:
            tn = torch.full((1,), int(ts[i + 1]), device=device, dtype=torch.long)
            noise = torch.randn(x_in.shape, device=device, generator=g)
            x = r * x + (1 - r) * sched.add_noise(x_in, noise, tn)
    seen[len(ts)] = (0, (r * x + (1 - r) * x_in)[0].cpu().numpy())
    return seen


def compute(args) -> dict:
    """Run the forward noising and the model's reverse (inpainting) process on one patch."""
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    size = cfg["patch"]
    name = json.loads((args.cache / "splits.json").read_text())["test"][0]
    pair = load_cached(args.cache, name)
    seg = np.asarray(pair.seg)
    comps = components(seg == 1)
    sizes = np.bincount(comps.ravel())[1:]
    ok = [i + 1 for i, s in enumerate(sizes) if 40 <= s <= 400]
    lid = min(ok, key=lambda i: abs(sizes[i - 1] - np.median(sizes)))
    les = comps == lid
    image = np.asarray(pair.image[list(TIMEPOINTS["baseline"])], np.float32)
    brain = image[0] != 0
    region = binary_dilation(les, STRUCT_26, iterations=2) & brain
    cen = np.round(np.argwhere(region).mean(0)).astype(int)
    p_img, p_reg, p_les = crop(image, cen, size), crop(region, cen, size), crop(les & region, cen, size)
    z = int(np.argmax(p_reg.sum((0, 1))))

    keep = {0, args.steps // 5, 2 * args.steps // 5, 3 * args.steps // 5, 4 * args.steps // 5}
    rev = reverse_inputs(model, p_img, p_reg, p_les, args.steps, keep, device)
    rev_frames = [rev[k] for k in sorted(rev)]
    ts = [t for t, _ in rev_frames]  # same timesteps in both rows: T ... 0
    x0 = torch.from_numpy(p_img[None]).float()
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(x0.shape, generator=g)
    fwd = [x0[0, 0].numpy() if t == 0 else
           model.scheduler.add_noise(x0, noise, torch.tensor([t]))[0, 0].numpy() for t in ts]
    return {
        "name": name, "t": np.array(ts),
        "forward": np.stack([f[:, :, z] for f in fwd]),
        "reverse": np.stack([img[0][:, :, z] for _, img in rev_frames]),
        "region": p_reg[:, :, z], "lesion": p_les[:, :, z],
        "brain_values": p_img[0][p_img[0] != 0],
    }


def whole_slice(args, ts: list[int]) -> tuple[list[np.ndarray], np.ndarray]:
    """Forward noising of a whole axial FLAIR slice of the same test pair with the model's
    schedule (cosine, T = 1000); no network is needed for the forward process."""
    from monai.networks.schedulers import DDPMScheduler

    name = json.loads((args.cache / "splits.json").read_text())["test"][0]
    pair = load_cached(args.cache, name)
    flair = np.asarray(pair.image[list(TIMEPOINTS["baseline"])][0], np.float32)
    brain = flair != 0
    z = int(np.argmax(brain.sum((0, 1))))  # largest axial section of the brain
    x0 = flair[:, :, z]
    ab = DDPMScheduler(num_train_timesteps=1000, **SCHEDULE).alphas_cumprod.numpy()
    eps = np.random.default_rng(0).standard_normal(x0.shape).astype(np.float32)
    frames = [x0 if t == 0 else np.sqrt(ab[t]) * x0 + np.sqrt(1 - ab[t]) * eps for t in ts]
    return frames, flair[brain]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("figures/ddpm_process"))
    ap.add_argument("--mid", type=int, nargs=2, default=(595, 394),
                    help="steps shown as x_t and x_{t-1}")
    ap.add_argument("--replot", action="store_true",
                    help="redraw from <out>.npz without running the model")
    args = ap.parse_args()
    npz = args.out.with_suffix(".npz")
    if args.replot:
        d = dict(np.load(npz, allow_pickle=False))
    else:
        if args.checkpoint is None:
            ap.error("--checkpoint is required unless --replot")
        d = compute(args)
        np.savez_compressed(npz, **{k: np.asarray(v) for k, v in d.items()})

    # one row, as in the classic DDPM illustration: x_T ... x_t, x_{t-1} ... x_0, from the
    # forward noising of the real patch; x_t and x_{t-1} are two intermediate steps chosen far
    # enough apart to be told apart (--mid), not consecutive steps
    ts = [999, args.mid[0], args.mid[1], 0]
    labels = [r"$x_T$", r"$x_t$", r"$x_{t-1}$", r"$x_0$"]
    images, bvals = whole_slice(args, ts)
    lim = np.percentile(bvals, [1, 99.7])
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig_w = 6.3
    w, dots, gap = 0.17, 0.07, 0.012
    total = 4 * w + 2 * dots + 5 * gap
    left = (1 - total) / 2
    ny, nx = images[0].T.shape
    pan = w * fig_w * ny / nx
    top_in, lab_in, bot_in = 0.36, 0.20, 0.36
    fig_h = top_in + pan + lab_in + bot_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    h = pan / fig_h
    y_img = (bot_in + lab_in) / fig_h
    # x positions: panel, dots, panel, panel, dots, panel
    slots = ["p", "d", "p", "p", "d", "p"]
    x, k = left, 0
    for sl in slots:
        if sl == "p":
            img, lab = images[k], labels[k]
            ax = fig.add_axes([x, y_img, w, h])
            ax.imshow(img.T, cmap="gray", vmin=lim[0], vmax=lim[1],
                      origin="lower", interpolation="nearest")
            ax.set_axis_off()
            fig.text(x + w / 2, y_img - 0.02, lab, ha="center", va="top", fontsize=9)
            x += w + gap
            k += 1
        else:
            fig.text(x + dots / 2, y_img + h / 2, "\u22ef", ha="center", va="center",
                     fontsize=12)
            x += dots + gap

    def arrow(y, rightwards, text):
        a, b = (left, left + total) if rightwards else (left + total, left)
        fig.patches.append(FancyArrowPatch((a, y), (b, y), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=9, color="0.2",
                                           lw=0.9))
        fig.text(0.5, y + (0.03 if rightwards else -0.03), text, ha="center",
                 va="bottom" if rightwards else "top", fontsize=8)

    arrow(y_img + h + 0.10 / fig_h, True, r"Reverse process $p_\theta(x_{t-1}\mid x_t)$")
    arrow(y_img - (lab_in + 0.08) / fig_h, False, r"Forward process $q(x_t\mid x_{t-1})$")
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300)
    print("saved", args.out, "shown t", ts, "pair", str(d["name"]))


if __name__ == "__main__":
    main()
