"""Diagram of the denoising U-Net with its real input and output (Materials and methods).

The architecture follows `configs/inpaint3d.yaml` and `synthsel.diffusion.ddpm.build_model` (MONAI
`DiffusionModelUNet`, spatial_dims=3): levels 96^3/64, 48^3/128, 24^3/256, 12^3/256, self-attention
only at 12^3, 2 residual blocks per level in the encoder and 3 in the decoder.

Input and output panels are real: one ImaginEM test patch (the same lesion as the diffusion-process
figure, `plot_ddpm_figure.py`), noised to step --t, fed once through the trained model. The 8 input
channels are the noisy image x_t (FLAIR, T1), the image with R blanked (FLAIR, T1), R, L and the
two contrast-availability maps; the 2 output channels are v-hat for FLAIR and T1. Axial slice
through R. The arrays are saved to <out>_io.npz; --replot redraws without the model.

    uv run --extra dl --extra viz python -I scripts/figures/plot_unet_figure.py \
        --checkpoint runs/inpaint3d/step_120000.pt --out figures/unet
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: F401

LEVELS = [(96, 64), (48, 128), (24, 256), (12, 256)]  # (side in voxels, channels)
ATTN = [False, False, False, True]
# encoder, decoder and middle block: fill and edge colours
ENC, ENC_E = "#d6e6f4", "#2f6c9f"
DEC, DEC_E = "#fbe2cc", "#c0661e"
MID, MID_E = "#e6e6e6", "0.35"


def compute(args) -> dict:
    """One forward pass of the trained model on a real test patch; axial slices of its I/O."""
    import torch
    from scipy.ndimage import binary_dilation

    from synthsel.data.imaginem import load_cached
    from synthsel.diffusion.inpaint import load_model
    from synthsel.diffusion.patches import TIMEPOINTS, crop
    from synthsel.dynamics.evolution import components
    from synthsel.synthesis.copy_paste import STRUCT_26

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    size = cfg["patch"]
    # same patch as plot_ddpm_figure.py
    name = json.loads((args.cache / "splits.json").read_text())["test"][0]
    pair = load_cached(args.cache, name)
    comps = components(np.asarray(pair.seg) == 1)
    sizes = np.bincount(comps.ravel())[1:]
    ok = [i + 1 for i, s in enumerate(sizes) if 40 <= s <= 400]
    lid = min(ok, key=lambda i: abs(sizes[i - 1] - np.median(sizes)))
    les = comps == lid
    image = np.asarray(pair.image[list(TIMEPOINTS["baseline"])], np.float32)
    region = binary_dilation(les, STRUCT_26, iterations=2) & (image[0] != 0)
    cen = np.round(np.argwhere(region).mean(0)).astype(int)
    p_img, p_reg = crop(image, cen, size), crop(region, cen, size)
    p_les = crop(les & region, cen, size)
    z = int(np.argmax(p_reg.sum((0, 1))))

    with torch.no_grad():
        x0 = torch.from_numpy(p_img[None]).float().to(device)
        r = torch.from_numpy(p_reg[None, None].astype(np.float32)).to(device)
        le = torch.from_numpy(p_les[None, None].astype(np.float32)).to(device)
        av = torch.ones(1, model.C, device=device)
        g = torch.Generator().manual_seed(0)
        noise = torch.randn(x0.shape, generator=g).to(device)
        tt = torch.tensor([args.t], device=device)
        xt = model.scheduler.add_noise(x0.cpu(), noise.cpu(), tt.cpu()).to(device)
        cond = model.condition(x0, r, le, av)
        net_in = torch.cat([xt, cond], 1)
        v = model.net(net_in, tt)
    inp = net_in[0, :, :, :, z].float().cpu().numpy()
    out = v[0, :, :, :, z].float().cpu().numpy()
    return {"name": name, "t": args.t, "inputs": inp, "outputs": out,
            "brain_values_flair": p_img[0][p_img[0] != 0],
            "brain_values_t1": p_img[1][p_img[1] != 0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--t", type=int, default=400, help="diffusion step of the example input")
    ap.add_argument("--out", type=Path, default=Path("figures/unet"))
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    npz = args.out.with_name(args.out.name + "_io.npz")
    if args.replot:
        d = dict(np.load(npz, allow_pickle=False))
    else:
        if args.checkpoint is None:
            ap.error("--checkpoint is required unless --replot")
        d = compute(args)
        np.savez_compressed(npz, **{k: np.asarray(v) for k, v in d.items()})

    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig_w, fig_h = 6.3, 2.3
    y0, y1 = 5.0, 43.0
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(y0, y1)
    ax.set_axis_off()
    bw, bh = 10.2, 5.2
    # a thumbnail of side `tw` x-units is square on paper
    tw = 4.6
    th = tw * (fig_w / 100) / (fig_h / (y1 - y0))

    def box(x, y, text, fc, ec, att=False):
        ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh,
                                    boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=1.3 if att else 0.7))
        ax.text(x, y, text, ha="center", va="center", fontsize=6.2, linespacing=1.1)

    def arrow(p, q, color="0.25", lw=0.8, **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color,
                                     lw=lw, shrinkA=0, shrinkB=0, **kw))

    def thumb(x, yc, img, vmin, vmax, cmap="gray"):
        ext = (x, x + tw, yc - th / 2, yc + th / 2)
        ax.imshow(img.T, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", extent=ext,
                  interpolation="nearest", aspect="auto", zorder=2)
        ax.add_patch(Rectangle((x, yc - th / 2), tw, th, fill=False, ec="0.5", lw=0.4,
                               zorder=3))

    def size(level):
        side, ch = LEVELS[level]
        return f"{side}³ × {ch}"

    # ------------------------------------------------------------------ U-Net
    ys = [36, 27, 18, 9]
    xs_enc = [25.0, 29.3, 33.6, 37.9]
    xs_dec = [100 - x for x in xs_enc]
    for i, att in enumerate(ATTN):
        extra = "\n+ attention" if att else ""
        # MONAI's decoder blocks have one residual block more than the encoder's
        box(xs_enc[i], ys[i], "ResBlock ×2" + extra, ENC, ENC_E, att)
        box(xs_dec[i], ys[i], "ResBlock ×3" + extra, DEC, DEC_E, att)
        if i < len(LEVELS) - 1:  # skip connection, downsampling and upsampling
            arrow((xs_enc[i] + bw / 2 + 0.6, ys[i]), (xs_dec[i] - bw / 2 - 0.6, ys[i]),
                  color="0.55", lw=0.6)
            arrow((xs_enc[i], ys[i] - bh / 2 - 0.4), (xs_enc[i + 1], ys[i + 1] + bh / 2 + 0.4),
                  color=ENC_E)
            arrow((xs_dec[i + 1], ys[i + 1] + bh / 2 + 0.4), (xs_dec[i], ys[i] - bh / 2 - 0.4),
                  color=DEC_E)
            ym = (ys[i] + ys[i + 1]) / 2
            ax.text((xs_enc[i] + xs_enc[i + 1]) / 2 - 1.8, ym, size(i + 1), ha="right",
                    va="center", fontsize=6, color=ENC_E)
            ax.text((xs_dec[i] + xs_dec[i + 1]) / 2 + 1.8, ym, size(i + 1), ha="left",
                    va="center", fontsize=6, color=DEC_E)
    box(50, ys[-1], "Middle block\n+ attention", MID, MID_E, True)
    arrow((xs_enc[-1] + bw / 4, ys[-1] + bh / 2 + 0.4),
          (xs_dec[-1] - bw / 4, ys[-1] + bh / 2 + 0.4),
          color="0.55", lw=0.6, connectionstyle="arc3,rad=-0.25")
    arrow((xs_enc[-1] + bw / 2 + 0.5, ys[-1]), (50 - bw / 2 - 0.5, ys[-1]))
    arrow((50 + bw / 2 + 0.5, ys[-1]), (xs_dec[-1] - bw / 2 - 0.5, ys[-1]))
    ax.text(50, ys[0] + 0.9, "skip connections", ha="center", va="bottom", fontsize=6,
            color="0.45")
    for x_ in (xs_enc[0], xs_dec[0]):
        ax.text(x_, ys[0] + bh / 2 + 0.7, size(0), ha="center", va="bottom", fontsize=6,
                color=ENC_E if x_ < 50 else DEC_E)

    # ------------------------------------------------------------------ input and output
    # sizes only; the channels are listed in the caption
    ax.text(9.0, ys[0], "Input\n96\u00b3 \u00d7 8", ha="center", va="center", fontsize=6.6,
            linespacing=1.25)
    arrow((14.0, ys[0]), (xs_enc[0] - bw / 2 - 0.4, ys[0]))
    arrow((xs_dec[0] + bw / 2 + 0.4, ys[0]), (86.0, ys[0]))
    ax.text(91.0, ys[0], "Output\n96\u00b3 \u00d7 2", ha="center", va="center", fontsize=6.6,
            linespacing=1.25)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300)
    print("saved", args.out, "pair", str(d["name"]), "t", int(d["t"]))


if __name__ == "__main__":
    main()
