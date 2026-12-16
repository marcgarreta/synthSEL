"""Training and inference of the inpainting model, for lesion filling or lesion synthesis.

Layout after MSRepaint's Fig. 1 (Zhang J. et al., 2025). (a) Training: a real ImaginEM training
patch x_0, a `healthy` region R (normal-appearing tissue, L empty) drawn by the training sampler
(`synthsel.diffusion.patches.InpaintPatches`), the network input with R blanked, the noisy image
x_t, the U-Net and the weighted v-loss. (b) Inference, lesion filling: an ImaginEM test follow-up
y with a new lesion, R = the lesion, L empty; the reverse loop (U-Net -> DDIM step -> known
voxels outside R replaced, Eq. repaint) from noise to the filled patch. Everything is real: the
trained model (EMA weights) is run once on the patch. FLAIR, axial slice through R.

    uv run --extra dl --extra viz python -I scripts/figures/plot_filling_scheme.py --task filling \
        --checkpoint runs/inpaint3d/step_120000.pt --out figures/filling_scheme
    uv run --extra dl --extra viz python -I scripts/figures/plot_filling_scheme.py --task synthesis \
        --checkpoint runs/inpaint3d/step_120000.pt --out figures/synthesis_scheme

Synthesis: (a) a `lesion` training region (real lesion + margin = R, the lesion = L); (b) the
baseline of the same test pair, before the lesion appeared, with L = the real new-lesion shape
and R = L plus a 2-voxel margin inside the brain.
    (--replot redraws from <out>.npz without the model)
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def compute(args) -> dict:
    import torch
    from monai.networks.schedulers import DDIMScheduler

    import synthsel.diffusion.patches as P
    from synthsel.data.imaginem import load_cached
    from synthsel.diffusion.ddpm import SCHEDULE
    from synthsel.diffusion.inpaint import load_model
    from synthsel.dynamics.evolution import components

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    size = cfg["patch"]
    splits = json.loads((args.cache / "splits.json").read_text())

    # ---------------------------------------------------------------- (a) a training patch
    kind = "healthy" if args.task == "filling" else "lesion"
    train = splits["train"][0]
    centres, orig = [], P.crop

    def spy(array, centre, size_, fill=0.0):
        centres.append(np.asarray(centre).copy())
        return orig(array, centre, size_, fill)

    P.crop = spy
    area = (np.asarray(load_cached(args.cache, train).image[0]) != 0).sum((0, 1))
    for seed in range(args.seed, args.seed + 400):  # first readable, cerebral healthy draw
        ds = P.InpaintPatches(str(args.cache), [train], size=size, kind_p={kind: 1.0},
                              seed=seed)
        centres.clear()
        torch.manual_seed(seed)
        b = ds[0]
        ref = b["lesion"] if kind == "lesion" else b["region"]
        zl = int(np.argmax((ref[0].numpy() > 0).sum((0, 1))))
        zz = int(centres[0][2] - size // 2 + zl)
        if (300 <= int(b["region"].sum()) <= 1500 and 0 <= zz < len(area)
                and (kind != "lesion" or int(b["lesion"].sum()) >= 150)
                and area[zz] >= 0.85 * area.max()):
            break
    P.crop = orig
    x0 = b["image"].float()[None]  # (1, 2, 96, 96, 96)
    reg = b["region"][0].numpy() > 0
    les_tr = b["lesion"][0].numpy() > 0
    zt = zl
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(x0.shape, generator=g)
    xt = model.scheduler.add_noise(x0, noise, torch.tensor([args.t]))
    tr = {"tr_x0": x0[0, 0, :, :, zt].numpy(), "tr_R": reg[:, :, zt], "tr_L": les_tr[:, :, zt],
          "tr_in": (x0[0, 0] * (1 - b["region"][0].float()))[:, :, zt].numpy(),
          "tr_xt": xt[0, 0, :, :, zt].numpy()}

    # ---------------------------------------------------------------- (b) filling a test lesion
    # filling: the follow-up with its new lesion, R = the lesion, L empty. synthesis: the
    # baseline of the same pair (no lesion there yet), L = the real new-lesion shape, R = L plus
    # a 2-voxel margin inside the brain (the `lesion` kind of region)
    from scipy.ndimage import binary_dilation

    from synthsel.synthesis.copy_paste import STRUCT_26

    pair = load_cached(args.cache, args.case)
    tp = "followup" if args.task == "filling" else "baseline"
    image = np.asarray(pair.image[list(P.TIMEPOINTS[tp])], np.float32)
    new = np.asarray(pair.seg) == 2
    comps = components(new)
    lid = int(np.argmax(np.bincount(comps.ravel())[1:])) + 1
    cen = np.round(np.argwhere(comps == lid).mean(0)).astype(int)
    y = P.crop(image, cen, size)
    l_np = P.crop(new, cen, size)
    if args.task == "filling":
        r_np, l_np = l_np, np.zeros_like(l_np)
    else:
        r_np = binary_dilation(l_np, STRUCT_26, iterations=2) & (y[0] != 0)
    zi = int(np.argmax(r_np.sum((0, 1))))
    y_t = torch.from_numpy(y[None]).float().to(device)
    r = torch.from_numpy(r_np[None, None].astype(np.float32)).to(device)
    le = torch.from_numpy(l_np[None, None].astype(np.float32)).to(device)
    av = torch.ones(1, model.C, device=device)
    sched = DDIMScheduler(num_train_timesteps=model.T, **SCHEDULE)
    sched.set_timesteps(args.steps, device=device)
    ts = list(sched.timesteps)
    keep = {args.show, args.show + 1}
    frames = {}
    gen = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        cond = model.condition(y_t, r, le, av)
        x = torch.randn(y_t.shape, device=device, generator=gen)
        for i, t in enumerate(ts):
            if i in keep:
                frames[i] = (int(t), x[0, 0, :, :, zi].float().cpu().numpy())
            v = model.net(torch.cat([x, cond], 1), torch.full((1,), int(t), device=device))
            x, _ = sched.step(v, int(t), x, eta=0.0, generator=gen)
            if i < len(ts) - 1:
                nz = torch.randn(y_t.shape, device=device, generator=gen)
                tn = torch.full((1,), int(ts[i + 1]), device=device, dtype=torch.long)
                x = r * x + (1 - r) * sched.add_noise(y_t, nz, tn)
        out = (r * x + (1 - r) * y_t)[0, 0, :, :, zi].float().cpu().numpy()
    (t_a, xa), (t_b, xb) = frames[args.show], frames[args.show + 1]
    return {**tr, "train_pair": train, "case": args.case, "t_train": args.t,
            "task": args.task, "inf_y": y[0, :, :, zi], "inf_R": r_np[:, :, zi],
            "inf_L": l_np[:, :, zi], "inf_xt": xa, "inf_xt1": xb,
            "inf_t": np.array([t_a, t_b]), "inf_out": out,
            "flair_brain": image[0][image[0] != 0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--task", choices=["filling", "synthesis"], default="filling")
    ap.add_argument("--case", default="TTO_04_05", help="ImaginEM test pair with a new lesion")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--t", type=int, default=500, help="noise level of the training example")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--show", type=int, default=60, help="DDIM step shown as x_t")
    ap.add_argument("--out", type=Path, default=Path("figures/filling_scheme"))
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    npz = args.out.with_suffix(".npz")
    if args.replot:
        d = dict(np.load(npz, allow_pickle=False))
    else:
        if args.checkpoint is None:
            ap.error("--checkpoint is required unless --replot")
        d = compute(args)
        np.savez_compressed(npz, **{k: np.asarray(v) for k, v in d.items()})

    lim = np.percentile(d["flair_brain"], [1, 99.7])
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig_w, fig_h = 6.3, 2.9
    fig = plt.figure(figsize=(fig_w, fig_h))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.set_axis_off()
    pw = 0.105
    ph = pw * fig_w / fig_h

    def frame(y0, y1, title):
        bg.add_patch(FancyBboxPatch((0.008, y0), 0.984, y1 - y0,
                                    boxstyle="round,pad=0.004,rounding_size=0.015",
                                    fc="none", ec="0.55", lw=0.7))
        bg.text(0.02, y1 - 0.012, title, ha="left", va="top", fontsize=7.5, fontweight="bold")

    synth = str(d["task"]) == "synthesis" if "task" in d else False
    LCOL = "#1b9e77"

    def img(x, y, a, label, mask=None, binary=False, lmask=None):
        ax = fig.add_axes([x, y, pw, ph])
        if binary:
            ax.imshow(a.T, cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest")
        else:
            ax.imshow(a.T, cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower",
                      interpolation="nearest")
        for m, col in ((mask, "#d62728"), (lmask, LCOL)):
            if m is not None and np.asarray(m).any():
                ax.contour(np.asarray(m).T.astype(float), levels=[0.5], colors=col,
                           linewidths=0.6, origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_linewidth(0.4)
            s_.set_color("0.5")
        bg.text(x + pw / 2, y - 0.015, label, ha="center", va="top", fontsize=6.6)

    def box(x, y, w, h, text, fc="#e6e6e6"):
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                    fc=fc, ec="0.35", lw=0.7))
        bg.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6,
                linespacing=1.2)

    def arrow(p, q, **kw):
        bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7,
                                     color=kw.pop("color", "0.25"), lw=0.8, shrinkA=0,
                                     shrinkB=0, **kw))

    # ---------------------------------------------------------------- (a) training
    ya = 0.70
    trl = d["tr_L"] if (synth and "tr_L" in d) else None
    frame(0.60, 0.985, "(a) Training (a real lesion as the region to paint)" if synth
          else "(a) Training (the healthy region that teaches filling)")
    xs = [0.03, 0.15, 0.27, 0.42]
    img(xs[0], ya, d["tr_x0"], "Real patch $x_0$")
    img(xs[1], ya, d["tr_x0"], "Region $R$, lesion $L$" if synth else "Region $R$, $L=\\emptyset$",
        mask=d["tr_R"], lmask=trl)
    img(xs[2], ya, d["tr_in"], "$(1-R)\\odot x_0$")
    img(xs[3], ya, d["tr_xt"], "Noisy $x_t$")
    arrow((xs[0] + pw + 0.004, ya + ph / 2), (xs[1] - 0.004, ya + ph / 2))
    arrow((xs[1] + pw + 0.004, ya + ph / 2), (xs[2] - 0.004, ya + ph / 2))
    bg.text(xs[2] + pw + 0.022, ya + ph / 2, "+", ha="center", va="center", fontsize=9)
    ux = xs[3] + pw + 0.035
    box(ux, ya + 0.04, 0.15, ph - 0.08, "3D U-Net $f_\\theta$\n(input: $x_t$, $c$, $t$)")
    arrow((xs[3] + pw + 0.004, ya + ph / 2), (ux - 0.004, ya + ph / 2))
    lx = ux + 0.15 + 0.035
    box(lx, ya + 0.04, 0.215, ph - 0.08,
        "$\\hat v$ vs target $v$\nloss weighted 1 in $R$,\n0.1 outside (Eq. 3.4)", fc="white")
    arrow((ux + 0.15 + 0.004, ya + ph / 2), (lx - 0.004, ya + ph / 2))

    # ---------------------------------------------------------------- (b) inference
    yb = 0.14
    infl = d["inf_L"] if (synth and "inf_L" in d) else None
    frame(0.015, 0.575, "(b) Inference: lesion synthesis ($R$ = lesion + margin, $L$ = lesion)"
          if synth else "(b) Inference: lesion filling ($R$ = lesion, $L=\\emptyset$)")
    img(0.03, yb, d["inf_y"], "Input $y$" if synth else "Input $y$ (new lesion)")
    if synth:  # R in grey, L in white
        masks = d["inf_R"].astype(float) * 0.45
        masks[np.asarray(d["inf_L"]) > 0] = 1.0
        img(0.15, yb, masks, "Masks $R$, $L$", binary=True)
    else:
        img(0.15, yb, d["inf_R"].astype(float), "Region $R$", binary=True)
    img(0.30, yb, d["inf_xt"], "$x_t$", mask=d["inf_R"])
    bx = 0.30 + pw + 0.03
    box(bx, yb + 0.03, 0.13, ph - 0.06, "3D U-Net $f_\\theta$\n$\\rightarrow$ DDIM step\n"
        "$\\rightarrow$ keep $y$\noutside $R$ (Eq. 3.3)")
    img(bx + 0.13 + 0.03, yb, d["inf_xt1"], "$x_{t-1}$", mask=d["inf_R"])
    ox = 0.865
    img(ox, yb, d["inf_out"], "Synthetic $\\hat x_0$" if synth else "Filled $\\hat x_0$",
        mask=d["inf_R"])
    arrow((0.15 + pw + 0.004, yb + ph / 2), (0.30 - 0.004, yb + ph / 2))
    arrow((0.30 + pw + 0.004, yb + ph / 2), (bx - 0.004, yb + ph / 2))
    arrow((bx + 0.13 + 0.004, yb + ph / 2), (bx + 0.13 + 0.03 - 0.004, yb + ph / 2))
    x1 = bx + 0.13 + 0.03 + pw
    arrow((x1 + 0.004, yb + ph / 2), (ox - 0.004, yb + ph / 2))
    bg.text((x1 + ox) / 2, yb + ph / 2 + 0.03, "$\\cdots$", ha="center", va="bottom",
            fontsize=8)
    # loop arrow: x_{t-1} becomes the next x_t
    arrow((bx + 0.13 + 0.03 + pw / 2, yb + ph + 0.006), (0.30 + pw / 2, yb + ph + 0.006),
          connectionstyle="arc3,rad=0.3", color="#b22222")
    bg.text((0.30 + bx + 0.13 + 0.03 + pw) / 2, yb + ph + 0.012, "repeated for 100 DDIM steps",
            ha="center", va="bottom", fontsize=6.3, color="#b22222")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300)
    print("saved", args.out, "train pair", str(d["train_pair"]), "case", str(d["case"]))


if __name__ == "__main__":
    main()
