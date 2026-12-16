"""Methods figure of lesion synthesis: cross-sectional (a) and longitudinal (b), same baseline.

Both panels start from the same real ImaginEM test baseline patch, so the figure shows that the
two tasks differ only in how the lesion masks are chosen; the rendering is the same 3D
inpainting model (Figure "Training and inference of the inpainting model"), and its style
(frames, R red, L green, black-and-white masks, U-Net icon) is that of
`scripts/figures/plot_inpaint_overview.py`.

(a) Cross-sectional: lesions shaped like real training-split lesions (`LesionBank`) are placed
    in allowed tissue of the baseline (as in `scripts/synthesis/make_newlesion_cases.py synth`) and
    painted with R = lesion + 1-voxel margin, L = lesion. Label = real + inserted lesions.
(b) Longitudinal: the masks evolve with a known change (one lesion grows, one new lesion at
    t1, the others stable) and only the changed voxels are repainted at each step; the data
    are those of `scripts/figures/plot_pipeline.py` (figures/pipeline_overview.npz). The growth rate of
    that example (1 mm per step) is a display choice, larger than realistic SEL growth.

    uv run --extra dl --extra viz python -I scripts/figures/plot_synthesis_methods.py \
        --checkpoint runs/inpaint3d/step_120000.pt --out figures/synthesis_methods

The cross-sectional rendering is saved to <out>_cross.npz and reused unless --recompute.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from synthsel.data.imaginem import load_cached
from synthsel.diffusion.patches import crop
from synthsel.dynamics.evolution import EvolutionConfig, components, evolve_step

SIZE = 96
RCOL, LCOL = "#d62728", "#1b9e77"  # as in plot_inpaint_overview.py


def baseline_patch(cache: Path, name: str) -> tuple:
    """The 96^3 baseline crop of `plot_pipeline.py` (same lesion choice and centre)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "plot_pipeline", Path(__file__).with_name("plot_pipeline.py"))
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    pair = load_cached(cache, name, mmap=False)
    full = components(pair.lesions("baseline"))
    target = pp.pick_lesion(full, pair.spacing, 60.0, 400.0)
    centre = np.round(np.argwhere(full == target).mean(0)).astype(int)
    image = crop(pair.image[:2].astype(np.float32), centre, SIZE)
    seg = crop(np.asarray(pair.seg), centre, SIZE)
    return pair, image, seg


def simulate_cross(args, ref_image: np.ndarray, zs: int) -> dict:
    import torch

    from synthsel.diffusion.inpaint import load_model, render_step_diffusion
    from synthsel.dynamics.bank import LesionBank
    from synthsel.synthesis.copy_paste import csf_mask

    pair, image, seg = baseline_patch(args.cache, args.pair)
    if not np.allclose(image, ref_image, atol=1e-3):
        raise SystemExit("baseline crop differs from figures/pipeline_overview.npz")
    brain = image[0] != 0
    base = components(seg == 1)
    allowed = brain & ~csf_mask(image[1], brain) & ~(seg > 1)
    # keep the inserted lesions on the displayed slice and inside the displayed window
    show = np.zeros_like(allowed)
    lo, hi = args.view
    show[lo + 4:hi - 4, lo + 4:hi - 4, max(0, zs - 6):zs + 7] = True
    rng = np.random.default_rng(args.seed)
    donors = json.loads((args.cache / "splits.json").read_text())["train"]
    bank = LesionBank(str(args.cache), donors, max_lesions=300, min_mm3=40, max_mm3=200,
                      seed=args.seed)
    cfg = EvolutionConfig(p_grow=0.0, p_shrink=0.0, n_new=(args.n_new, args.n_new))
    step = evolve_step(base, allowed & show, pair.spacing, {}, {}, 1, cfg, rng, bank.sample)
    new_ids = [c.lesion for c in step.changes if c.kind == "new"]
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, mcfg = load_model(args.checkpoint, device)
    out = render_step_diffusion(model, image, step, brain, mcfg["patch"], steps=args.ddim_steps,
                                device=device, seed=args.seed, batch=1, available=(True, True))
    # R and L exactly as render_step_diffusion builds them (new lesion + 1-voxel margin)
    from scipy.ndimage import binary_dilation

    from synthsel.synthesis.copy_paste import STRUCT_26

    new = np.isin(step.labels, new_ids)
    region = (binary_dilation(new, STRUCT_26) & (step.labels == 0) | step.to_lesion) & brain
    vols = [c.volume_after_mm3 for c in step.changes if c.kind == "new"]
    print(f"inserted {len(new_ids)} lesions: {[round(v) for v in vols]} mm3", flush=True)
    return {"image": image, "out": out, "labels_before": base, "labels_after": step.labels,
            "region": region, "lesion": step.to_lesion & brain, "new_vol": np.asarray(vols)}


def crop_view(masks: list[np.ndarray], zs: int, margin: int) -> tuple[slice, slice]:
    """Square in-plane window around every lesion of the displayed slice, plus `margin`."""
    m = np.zeros(masks[0].shape[:2], bool)
    for a in masks:
        m |= np.asarray(a)[:, :, zs] > 0
    pts = np.argwhere(m)
    lo, hi = pts.min(0) - margin, pts.max(0) + margin + 1
    side = int((hi - lo).max())
    centre = (lo + hi) // 2
    lo = np.clip(centre - side // 2, 0, np.asarray(m.shape) - side)
    return slice(int(lo[0]), int(lo[0]) + side), slice(int(lo[1]), int(lo[1]) + side)


def plot(cross: dict, lon: dict, zs: int, view: tuple[slice, slice], out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from scipy.ndimage import center_of_mass
    from scipy.ndimage import label as label_cc

    flip = bool(lon["flip_x"])
    vx, vy = view

    def sl(vol):
        a = np.asarray(vol)[vx, vy, zs]
        return a[::-1] if flip else a

    images, labels, regions = lon["images"], lon["labels"], lon["regions"]
    changes = json.loads(str(lon["changes"]))
    target = int(lon["target"])
    new_ids = sorted({c["lesion"] for c in changes if c["kind"] == "new"})
    # z-scored FLAIR: white matter ~0.7, lesions ~1.2; a wider window than the 1-99.5 %
    # percentiles keeps lesions brighter than white matter instead of both saturated
    lim = (-2.0, 1.8)

    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig_w, fig_h, H0 = 6.3, 6.2, 5.0
    dy = fig_h - H0  # extra height (in) for the row "change vs t0", below y = 0
    fig = plt.figure(figsize=(fig_w, fig_h))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(-dy / H0, 1.0)  # data units: fractions of the original 5 in height
    bg.set_axis_off()
    asp = fig_w / H0  # image height / width in data units
    GREY = "0.35"

    def frame(x0, y0, x1, y1, title):
        bg.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                    boxstyle="round,pad=0.003,rounding_size=0.012",
                                    fc="none", ec="0.78", lw=0.6))
        bg.text(x0 + 0.012, y1 - 0.014, title, ha="left", va="top", fontsize=7.5,
                fontweight="bold")

    def rgb(hexcol):
        return np.asarray([int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)])

    def img(x, y, w, a, binary=False, R=None, L=None, point=None, top=None, label=None,
            diff=None):
        """A slice. Masks (binary): white lesions, L filled green, the rest of R filled red.
        Images: plain, with a red arrow at each connected part of `point`. `diff`: a signed
        change drawn with a diverging map over (-diff, +diff) z-units."""
        h = w * asp
        ax = fig.add_axes([x, (y * H0 + dy) / fig_h, w, w * fig_w / fig_h])
        a = np.asarray(a, float)
        if binary:
            out_ = np.repeat(a[..., None], 3, axis=2)
            if R is not None:
                out_[np.asarray(R) & ~(np.asarray(L) if L is not None else False)] = rgb(RCOL)
            if L is not None:
                out_[np.asarray(L)] = rgb(LCOL)
            ax.imshow(out_.transpose(1, 0, 2), origin="lower", interpolation="nearest")
        elif diff is not None:
            ax.imshow(a.T, cmap="RdBu_r", vmin=-diff, vmax=diff, origin="lower",
                      interpolation="nearest")
        else:
            ax.imshow(a.T, cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower",
                      interpolation="nearest")
        if point is not None and np.asarray(point).any():
            lab, n = label_cc(np.asarray(point))
            size = a.shape[0]
            off = 0.2 * size
            cs = np.asarray(center_of_mass(np.ones_like(lab), lab, range(1, n + 1)))
            group = cs.mean(0)
            for cx, cy in cs:
                # each arrow comes from outside the group of lesions, so arrows do not cross;
                # a lone lesion gets its arrow from the side of the image centre
                d = np.asarray([cx, cy]) - group
                if n == 1 or np.linalg.norm(d) < 1:
                    d = np.asarray([cx, cy]) - size / 2
                d = d / (np.linalg.norm(d) + 1e-6)
                if n == 1:
                    d = -d  # point towards the centre: the arrow stays inside the image
                ax.annotate("", xy=(cx, cy), xytext=(cx + off * d[0], cy + off * d[1]),
                            arrowprops=dict(arrowstyle="-|>", color=RCOL, lw=0.9, shrinkA=0,
                                            shrinkB=2.5, mutation_scale=7))
        ax.set_xlim(-0.5, a.shape[0] - 0.5)
        ax.set_ylim(-0.5, a.shape[1] - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_linewidth(0.4)
            s_.set_color("0.6")
        if top:
            bg.text(x + w / 2, y + h + 0.008, top, ha="center", va="bottom", fontsize=6.3)
        if label:
            bg.text(x + w / 2, y - 0.010, label, ha="center", va="top", fontsize=6.3,
                    color="0.25")
        return h

    def arrow(p0, p1, text=None, above=True):
        bg.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, color=GREY,
                                     lw=0.8, shrinkA=0, shrinkB=0))
        if text:
            xm, ym = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            bg.text(xm, ym + (0.010 if above else -0.010), text, ha="center",
                    va="bottom" if above else "top", fontsize=6.0, color="0.25")

    def unet_icon(x, y, w, h):
        n = 4
        bw = w / (2 * n + 0.6)
        gap = bw * 0.6 / (2 * n - 1)
        bh = h / (n + 0.4)
        step = bh * 0.8
        centres = []
        for k in range(2 * n):
            kk = k if k < n else 2 * n - 1 - k
            bx = x + k * (bw + gap)
            by = y + h - bh - kk * step
            fc = "#a6cee3" if k < n else "#fdbf6f"
            if k in (n - 1, n):
                fc = "#cfcfcf"
            bg.add_patch(FancyBboxPatch((bx, by), bw, bh * 0.85, boxstyle="square,pad=0",
                                        fc=fc, ec="0.45", lw=0.4))
            centres.append((bx, by + bh * 0.425, bw))
        for k in range(n - 1):
            xl, yl, wl = centres[k]
            xr, yr, wr = centres[2 * n - 1 - k]
            bg.plot([xl + wl, xr], [yl, yr], color="0.6", lw=0.5, ls=(0, (2, 2)))

    w = 0.105
    h = w * asp
    row_label = dict(ha="left", va="center", fontsize=6.8, fontweight="bold")

    # ------------------------------------------------------------- (a) cross-sectional
    frame(0.008, 0.555, 0.992, 0.99, "(a) Cross-sectional synthesis: lesions added to one scan")
    ym, yi = 0.79, 0.595  # mask row, image row
    xa = [0.12, 0.42, 0.72]
    real_l = sl(cross["labels_before"] > 0)
    new_l = sl(cross["labels_after"] > 0) & ~real_l
    R, L = sl(cross["region"]), sl(cross["lesion"])
    img(xa[0], ym, w, real_l, binary=True, top="real lesions")
    img(xa[1], ym, w, sl(cross["labels_after"] > 0), binary=True, R=R, L=L,
        top="+ inserted lesions (known label)")
    img(xa[0], yi, w, sl(cross["image"][0]), label="real scan $y$")
    img(xa[1], yi, w, np.where(R, lim[0], sl(cross["image"][0])), point=new_l,
        label="input: $R$ blanked")
    img(xa[2], yi, w, sl(cross["out"][0]), point=new_l, label="synthetic scan")
    bg.text(0.02, ym + h / 2, "masks", **row_label)
    bg.text(0.02, yi + h / 2, "images", **row_label)
    arrow((xa[0] + w + 0.01, ym + h / 2), (xa[1] - 0.01, ym + h / 2),
          "shapes of real lesions\nplaced in allowed tissue")
    arrow((xa[0] + w + 0.01, yi + h / 2), (xa[1] - 0.01, yi + h / 2))
    ux, uw, uh = xa[1] + w + 0.035, 0.11, 0.075
    arrow((xa[1] + w + 0.008, yi + h / 2), (ux - 0.006, yi + h / 2))
    unet_icon(ux, yi + h / 2 - uh / 2, uw, uh)
    arrow((ux + uw + 0.006, yi + h / 2), (xa[2] - 0.008, yi + h / 2))
    arrow((xa[1] + w / 2, ym - 0.006), (xa[1] + w / 2, yi + h + 0.006))
    bg.text(xa[1] + w / 2 + 0.012, (ym + yi + h) / 2,
            "$R$ = lesion + 1 voxel,  $L$ = lesion", ha="left", va="center", fontsize=6.0,
            color="0.25")
    bg.text(xa[2] + w + 0.02, yi + h / 2, "one step:\nsame model as\nfor filling", ha="left",
            va="center", fontsize=6.0, color="0.4")

    # ------------------------------------------------------------- (b) longitudinal
    frame(0.008, -dy / H0 + 0.008, 0.992, 0.54,
          "(b) Longitudinal synthesis: masks evolve with a known change, $t_0 \\rightarrow t_3$")
    ym, yi = 0.31, 0.105
    xb = [0.12, 0.285, 0.45, 0.615]
    for k, x in enumerate(xb):
        lk = sl(labels[k] > 0)
        # L of step k: the voxels that became lesion at that step (grown shell, new lesion)
        Lk = None if k == 0 else sl(regions[k - 1] & (labels[k] > 0))
        Rk = None if k == 0 else sl(regions[k - 1])
        img(x, ym, w, lk, binary=True, top=f"$t_{k}$", R=Rk, L=Lk)
        if k == 0:
            img(x, yi, w, sl(images[0, 0]), label="real baseline")
        else:
            changed = sl(np.isin(labels[k], [target, *new_ids]))
            img(x, yi, w, sl(images[k, 0]), point=changed, label=f"synthetic $t_{k}$")
            arrow((x + w / 2, ym - 0.006), (x + w / 2, yi + h + 0.006))
        if k:
            arrow((xb[k - 1] + w + 0.008, ym + h / 2), (x - 0.008, ym + h / 2),
                  "evolve" if k == 1 else None)
            arrow((xb[k - 1] + w + 0.008, yi + h / 2), (x - 0.008, yi + h / 2))
    bg.text(xb[1] + w / 2 + 0.012, (ym + yi + h) / 2,
            "$R$ = changed voxels,\n$L$ = voxels that\nbecome lesion", ha="left",
            va="center", fontsize=6.0, color="0.25")
    bg.text((xb[0] + w + xb[1]) / 2, yi + h / 2 - 0.012, "repaint\n$R$", ha="center",
            va="top", fontsize=6.0, color="0.25")
    bg.text(0.02, ym + h / 2, "masks", **row_label)
    bg.text(0.02, yi + h / 2, "images", **row_label)
    # change against the baseline: where the model painted something different
    yc, dmax = -0.10, 1.0
    bg.text(0.02, yc + h / 2, "change\nvs $t_0$", **row_label)
    for k in range(1, 4):
        img(xb[k], yc, w, sl(images[k, 0] - images[0, 0]), diff=dmax,
            label=f"$t_{k}-t_0$")
        arrow((xb[k - 1] + w + 0.008, yc + h / 2), (xb[k] - 0.008, yc + h / 2)) if k > 1 else None
    cb = fig.add_axes([xb[0] + 0.3 * w, (yc * H0 + dy) / fig_h, 0.3 * w, w * fig_w / fig_h])
    cb.imshow(np.linspace(1, -1, 256)[:, None], cmap="RdBu_r", aspect="auto")
    cb.set_xticks([])
    cb.set_yticks([])
    for s_ in cb.spines.values():
        s_.set_linewidth(0.4)
        s_.set_color("0.6")
    for val, name in ((yc + h, f"+{dmax:g}"), (yc + h / 2, "0"), (yc, f"$-${dmax:g}")):
        bg.text(xb[0] + 0.62 * w, val, name, ha="left", va="center", fontsize=5.6, color="0.3")
    bg.text(xb[0] + 0.45 * w, yc - 0.010, "z-units", ha="center", va="top", fontsize=5.6,
            color="0.3")
    # per-lesion ground truth: the label produced with each follow-up
    vols = {"growing": [None] * 4, "new": [0.0, None, None, None]}
    for c in changes:
        key = "growing" if c["kind"] == "grow" else "new" if c["kind"] == "new" else None
        if key is None:
            continue
        vols[key][c["step"]] = c["volume_after_mm3"]
        if c["step"] == 1 and key == "growing":
            vols[key][0] = c["volume_before_mm3"]
    for key in vols:  # a lesion with no change at a step keeps its volume
        for k in range(1, 4):
            if vols[key][k] is None:
                vols[key][k] = vols[key][k - 1]
    tx, ty = 0.765, 0.40
    bg.text(tx + 0.11, ty + 0.035, "known change (mm$^3$)", ha="center", va="bottom",
            fontsize=6.3, fontweight="bold")
    cols = ["", "$t_0$", "$t_1$", "$t_2$", "$t_3$"]
    cx = [tx, tx + 0.085, tx + 0.125, tx + 0.165, tx + 0.205]
    for c_, x_ in zip(cols, cx, strict=True):
        bg.text(x_, ty, c_, ha="left" if not c_ else "center", va="center", fontsize=6.0)
    for r, key in enumerate(("growing", "new")):
        yy = ty - 0.035 * (r + 1)
        bg.text(cx[0], yy, key, ha="left", va="center", fontsize=6.0)
        for x_, val in zip(cx[1:], vols[key], strict=True):
            bg.text(x_, yy, f"{val:.0f}", ha="center", va="center", fontsize=6.0)
    bg.plot([tx, tx + 0.22], [ty - 0.017, ty - 0.017], color="0.6", lw=0.4)
    bg.text(tx + 0.11, 0.255,
            f"growth {float(lon['grow_mm']):g} mm/step,\nexaggerated for display;\n"
            "stable lesions are copied\nvoxel for voxel",
            ha="center", va="top", fontsize=5.8, color="0.4")
    # legend
    bg.text(0.12, -0.205,
            "masks: white = lesion, green = $L$ (painted as lesion), "
            "red = rest of $R$ (painted as normal tissue)\n"
            "images: arrows point at the repainted lesions;  change: synthetic $t_k$ minus the "
            "baseline (red: brighter, blue: darker)",
            ha="left", va="center", fontsize=6.0, color="0.25", linespacing=1.4)

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    print("saved", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--longitudinal", type=Path, default=Path("figures/pipeline_overview.npz"))
    ap.add_argument("--checkpoint", type=Path, default=Path("runs/inpaint3d/step_120000.pt"))
    ap.add_argument("--n-new", type=int, default=3)
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", type=int, nargs=2, default=[18, 78],
                    help="window used to place the inserted lesions (voxels)")
    ap.add_argument("--margin", type=int, default=11, help="display margin around lesions")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("figures/synthesis_methods"))
    args = ap.parse_args()
    lon = dict(np.load(args.longitudinal, allow_pickle=True))
    args.pair = str(lon["pair"])
    # display slice: the one that shows most of the growing and the new lesion (plot_pipeline)
    target = int(lon["target"])
    changes = json.loads(str(lon["changes"]))
    new_ids = sorted({c["lesion"] for c in changes if c["kind"] == "new"})
    last = lon["labels"][-1]
    score = ((last == target).sum((0, 1)) > 0) * (np.isin(last, new_ids).sum((0, 1)) > 0)
    score = score * ((last == target) | np.isin(last, new_ids)).sum((0, 1))
    zs = int(score.argmax())
    cache_npz = args.out.with_name(args.out.name + "_cross.npz")
    if cache_npz.exists() and not args.recompute:
        cross = dict(np.load(cache_npz))
    else:
        cross = simulate_cross(args, lon["images"][0], zs)
        np.savez_compressed(cache_npz, **cross)
    # window around the lesions that change: inserted (a), growing and new (b)
    inserted = (cross["labels_after"] > 0) & ~(cross["labels_before"] > 0)
    changing = np.isin(lon["labels"][-1], [target, *new_ids])
    view = crop_view([inserted, changing], zs, args.margin)
    plot(cross, lon, zs, view, args.out)


if __name__ == "__main__":
    main()
