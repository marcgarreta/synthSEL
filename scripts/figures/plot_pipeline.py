"""Overview figure of the method, from a real baseline to synthetic follow-ups, on real data.

One ImaginEM test baseline, cropped to a 96³ patch around a lesion: that lesion grows
concentrically (SEL-like), one new lesion (a real training-split lesion shape) appears at t1,
the other lesions stay stable. Every step is rendered by the trained 3D diffusion model.

    uv run --extra dl --extra viz python -I scripts/figures/plot_pipeline.py \
        --checkpoint runs/inpaint3d/step_120000.pt --out figures/pipeline_overview

The growth rate is a display choice (default 1 mm per step, so the rim is visible at ~0.9 mm
voxels); it is printed on the figure. The expensive part (diffusion) is saved to
<out>.npz and reused unless --recompute.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from synthsel.data.imaginem import load_cached
from synthsel.diffusion.patches import crop
from synthsel.dynamics.evolution import EvolutionConfig, EvolutionStep, components, evolve_step

SIZE = 96


def pick_lesion(labels: np.ndarray, spacing, lo_mm3: float, hi_mm3: float) -> int:
    """A baseline lesion of moderate volume, far enough from the volume edges for a 96³ crop."""
    voxel = float(np.prod(spacing))
    counts = np.bincount(labels.ravel())
    best, best_vol = 0, 0.0
    for lid in range(1, len(counts)):
        vol = counts[lid] * voxel
        if not lo_mm3 <= vol <= hi_mm3:
            continue
        c = np.argwhere(labels == lid).mean(0)
        if np.any(c < SIZE // 2) or np.any(c > np.asarray(labels.shape) - SIZE // 2):
            continue
        if vol > best_vol:
            best, best_vol = lid, vol
    if best == 0:
        raise SystemExit("no suitable lesion in this pair; try another --pair")
    return best


def simulate(args) -> dict:
    import torch

    from synthsel.diffusion.inpaint import load_model, render_step_diffusion
    from synthsel.dynamics.bank import LesionBank
    from synthsel.synthesis.copy_paste import csf_mask

    pair = load_cached(args.cache, args.pair, mmap=False)
    full = components(pair.lesions("baseline"))
    target_full = pick_lesion(full, pair.spacing, 60.0, 400.0)
    centre = np.round(np.argwhere(full == target_full).mean(0)).astype(int)
    image = crop(pair.image[:2].astype(np.float32), centre, SIZE)  # baseline FLAIR, T1
    seg = crop(np.asarray(pair.seg), centre, SIZE)
    brain = image[0] != 0
    base = components(seg == 1)
    target = int(base[SIZE // 2, SIZE // 2, SIZE // 2])
    if target == 0:  # the centre voxel is not in the lesion: take the largest one in the crop
        target = int(np.bincount(base.ravel())[1:].argmax() + 1)
    allowed = brain & ~csf_mask(image[1], brain) & ~(seg > 1)

    rng = np.random.default_rng(args.seed)
    donors = json.loads((args.cache / "splits.json").read_text())["train"]
    bank = LesionBank(str(args.cache), donors, max_lesions=300, min_mm3=args.new_mm3[0],
                      max_mm3=args.new_mm3[1], seed=args.seed)
    no_new = EvolutionConfig(n_new=(0, 0))
    kinds, rates = {target: "grow"}, {target: args.grow_mm}

    # new lesion: same axial slab as the growing lesion, away from it (so one slice shows both)
    z = np.argwhere(base == target)[:, 2]
    slab = np.zeros_like(allowed)
    slab[:, :, max(0, z.min() - 2): z.max() + 3] = True
    far = np.ones_like(allowed)
    far[SIZE // 2 - 14: SIZE // 2 + 15, SIZE // 2 - 14: SIZE // 2 + 15, :] = False

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, mcfg = load_model(args.checkpoint, device)
    labels, current = base, image
    images, label_maps, regions, blanked, changes = [image], [base], [], [], []
    for k in range(1, args.steps + 1):
        grow_step = evolve_step(labels, allowed, pair.spacing, kinds, rates, k, no_new, rng)
        step = grow_step
        if k == 1:
            new_step = evolve_step(grow_step.labels, allowed & slab & far, pair.spacing, {}, {},
                                   k, EvolutionConfig(n_new=(1, 1)), rng, bank.sample)
            new_changes = [c for c in new_step.changes if c.kind == "new"]
            step = EvolutionStep(new_step.labels, grow_step.to_lesion | new_step.to_lesion,
                                 grow_step.to_healthy, grow_step.changes + new_changes,
                                 new_step.sources)
        region = step.to_lesion | step.to_healthy
        blank = current.copy()
        blank[:, region] = np.nan
        out = render_step_diffusion(model, current, step, brain, mcfg["patch"],
                                    steps=args.ddim_steps, device=device, seed=args.seed + k,
                                    batch=1, available=(True, True))
        print(f"t{k}: rendered {int(region.sum())} changed voxels", flush=True)
        images.append(out)
        label_maps.append(step.labels)
        regions.append(region)
        blanked.append(blank)
        changes += [c.to_dict() for c in step.changes if c.kind != "stable"]
        labels, current = step.labels, out
    return {"images": np.stack(images), "labels": np.stack(label_maps),
            "regions": np.stack(regions), "blanked": np.stack(blanked), "target": target,
            "changes": json.dumps(changes), "pair": args.pair, "grow_mm": args.grow_mm,
            "spacing": np.asarray(pair.spacing), "flip_x": bool(pair.meta["affine"][0][0] < 0),
            "checkpoint": str(args.checkpoint), "ddim_steps": args.ddim_steps}


def plot(d: dict, out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import FancyArrowPatch

    images, labels, regions = d["images"], d["labels"], d["regions"]
    target = int(d["target"])
    changes = json.loads(str(d["changes"]))
    new_ids = sorted({c["lesion"] for c in changes if c["kind"] == "new"})
    n_steps = images.shape[0] - 1
    # display slice: the one showing most of the growing and the new lesion together
    last = labels[-1]
    score = ((last == target).sum((0, 1)) > 0) * ((np.isin(last, new_ids)).sum((0, 1)) > 0)
    score = score * ((last == target) | np.isin(last, new_ids)).sum((0, 1))
    zs = int(score.argmax()) if score.max() > 0 else int(np.argwhere(last == target)[:, 2].mean())
    view = slice(14, 82)

    def sl(vol):
        a = vol[view, view, zs]
        if bool(d["flip_x"]):
            a = a[::-1]
        return np.rot90(a)

    flair_lim = np.nanpercentile(images[0, 0][images[0, 0] != 0], [1, 99.5])
    t1_lim = np.nanpercentile(images[0, 1][images[0, 1] != 0], [1, 99.5])

    def show(ax, img, lim, title=None, cmap="gray"):
        ax.imshow(sl(img), cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if title:
            ax.set_title(title, fontsize=9)

    def contour(ax, mask, color, ls="-", lw=1.1):
        m = sl(mask.astype(float))
        if m.any():
            ax.contour(m, levels=[0.5], colors=color, linewidths=lw, linestyles=ls)

    C_GROW, C_NEW, C_STABLE, C_BASE = "#f28e2b", "#59a14f", "#9da3ad", "#4e9fd1"
    fig = plt.figure(figsize=(17, 8.2))
    gs = fig.add_gridspec(3, 12, left=0.02, right=0.985, top=0.86, bottom=0.04,
                          wspace=0.12, hspace=0.32)
    heads = [(0, 2, "① Input: real baseline"),
             (2, 5, "② Mask evolution (rules)"),
             (5, 8, "③ 3D diffusion inpainting"),
             (8, 12, "④ Synthetic follow-ups + ground truth")]
    centres = []
    for a, b, text in heads:
        x = 0.02 + (a + b) / 2 / 12 * 0.965
        centres.append(x)
        fig.text(x, 0.93, text, ha="center", va="center", fontsize=12, fontweight="bold")
    for a, _, _ in heads[1:]:  # arrows between the headers
        xb = 0.02 + a / 12 * 0.965
        fig.add_artist(FancyArrowPatch((xb - 0.012, 0.93), (xb + 0.012, 0.93),
                                       transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=20, color="#555555"))

    # ① input
    ax = fig.add_subplot(gs[0, 0:2])
    show(ax, images[0, 0], flair_lim, "FLAIR")
    ax = fig.add_subplot(gs[1, 0:2])
    show(ax, images[0, 1], t1_lim, "T1")
    ax = fig.add_subplot(gs[2, 0:2])
    show(ax, images[0, 0], flair_lim, "lesion mask")
    contour(ax, labels[0] > 0, C_BASE)

    # ② masks over time
    cmap = ListedColormap(["#111111", C_STABLE, C_GROW, C_NEW])
    sub = gs[0:2, 2:5].subgridspec(2, 2, wspace=0.06, hspace=0.32)
    for k in range(min(n_steps, 3) + 1):
        ax = fig.add_subplot(sub[divmod(k, 2)])
        lab = labels[k]
        cls = np.where(lab == target, 2, np.where(np.isin(lab, new_ids), 3, (lab > 0) * 1))
        ax.imshow(sl(images[0, 0]), cmap="gray", vmin=flair_lim[0], vmax=flair_lim[1],
                  alpha=0.45, interpolation="nearest")
        over = sl(cls.astype(float))
        ax.imshow(np.ma.masked_where(over == 0, over), cmap=cmap, vmin=0, vmax=3,
                  interpolation="nearest")
        for s in ax.spines.values():
            s.set_visible(False)
        contour(ax, labels[0] == target, "white", "--", 0.8)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"t{k}" + (" (baseline)" if k == 0 else ""), fontsize=9)
    ax = fig.add_subplot(gs[2, 2:5])
    ax.axis("off")
    ax.text(0.0, 0.95, "Each baseline lesion gets one change type:", fontsize=9, va="top")
    items = [(C_STABLE, "stable: unchanged, voxel for voxel"),
             (C_GROW, f"grow (SEL-like): concentric, {float(d['grow_mm']):g} mm per step"),
             (C_NEW, "new: shape of a real training-split lesion"),
             ("#e15759", "shrink: concentric erosion (not in this example)")]
    for i, (col, txt) in enumerate(items):
        y = 0.72 - i * 0.2
        ax.add_patch(plt.Rectangle((0.0, y - 0.06), 0.05, 0.12, color=col,
                                   transform=ax.transAxes))
        ax.text(0.08, y, txt, fontsize=9, va="center", transform=ax.transAxes)

    # ③ inpainting at t1
    blank = d["blanked"][0]
    ax = fig.add_subplot(gs[0, 5:8])
    shown = sl(blank[0])
    ax.imshow(np.nan_to_num(shown, nan=flair_lim[0]), cmap="gray", vmin=flair_lim[0],
              vmax=flair_lim[1], interpolation="nearest")
    ax.imshow(np.ma.masked_where(~np.isnan(shown), np.ones_like(shown)), cmap=ListedColormap(
        ["#e15759"]), alpha=0.85, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("input: t0 with region R blanked (red)\n+ mask L of voxels to paint as lesion",
                 fontsize=9)
    ax = fig.add_subplot(gs[1, 5:8])
    ax.axis("off")
    ax.text(0.5, 0.5,
            "MONAI 3D diffusion U-Net (68.6 M parameters)\n"
            "trained on ImaginEM FLAIR + T1, 96³ patches\n"
            "DDIM sampling; outside R the real image is\n"
            "kept at every step (RePaint-style)\n"
            "R = grown shell + new lesion (+1-voxel margin)",
            ha="center", va="center", fontsize=9,
            bbox={"boxstyle": "round,pad=0.6", "fc": "#f4f1ea", "ec": "#9da3ad"})
    ax = fig.add_subplot(gs[2, 5:8])
    show(ax, images[1, 0], flair_lim, "output t1: only R is repainted")
    contour(ax, regions[0], "#e15759", lw=0.8)

    # ④ output series
    for k in range(n_steps + 1):
        col = 8 + k if k < 4 else None
        if col is None:
            break
        ax = fig.add_subplot(gs[0, col])
        show(ax, images[k, 0], flair_lim, "t0 (real)" if k == 0 else f"t{k} (synthetic)")
        contour(ax, labels[k] == target, C_GROW)
        contour(ax, np.isin(labels[k], new_ids), C_NEW)
        contour(ax, labels[0] == target, "white", "--", 0.7)
        ax = fig.add_subplot(gs[1, col])
        show(ax, images[k, 1], t1_lim)
    ax = fig.add_subplot(gs[2, 8:12])
    ax.axis("off")
    voxel = float(np.prod(d["spacing"]))
    vols = [float((labels[k] == target).sum() * voxel) for k in range(n_steps + 1)]
    new_vol = [float(np.isin(labels[k], new_ids).sum() * voxel) for k in range(n_steps + 1)]
    rows = [["lesion", "type"] + [f"t{k}" for k in range(n_steps + 1)],
            [f"#{target}", "grow"] + [f"{v:.0f}" for v in vols],
            [f"#{new_ids[0]}" if new_ids else "-", "new"] + [f"{v:.0f}" for v in new_vol]]
    tab = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper center", cellLoc="center",
                   colWidths=[0.12, 0.12] + [0.14] * (n_steps + 1))
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.3)
    ax.text(0.5, 0.42, "ground truth per lesion: volume in mm³ (changes.json)",
            ha="center", fontsize=9, style="italic", transform=ax.transAxes)
    ax.text(0.5, 0.12,
            "evaluated by: inpainting accuracy (held-out), Jacobian of a registration\n"
            "(known vs measured change), realism vs real new lesions,\n"
            "new-lesion segmentation trained on synthetic, tested on real",
            ha="center", fontsize=8.5, transform=ax.transAxes, color="#444444")

    fig.suptitle(f"synthSEL: from a real baseline to synthetic follow-ups with known per-lesion "
                 f"change ({d['pair']}, axial FLAIR/T1, 96³ patch; growth {float(d['grow_mm']):g}"
                 f" mm/step for display)", fontsize=10, y=0.995, color="#444444")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(out.with_suffix(ext), dpi=200)
    print("saved", out.with_suffix(".png"), out.with_suffix(".pdf"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--pair", default="")
    ap.add_argument("--checkpoint", type=Path, default=Path("runs/inpaint3d/step_120000.pt"))
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--grow-mm", type=float, default=1.0)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-mm3", type=float, nargs=2, default=(60.0, 250.0),
                    help="volume range of the new lesion (mm^3); larger ones are easier to see")
    ap.add_argument("--out", type=Path, default=Path("figures/pipeline_overview"))
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    if not args.pair:
        args.pair = json.loads((args.cache / "splits.json").read_text())["test"][0]
    cache = args.out.with_suffix(".npz")
    if cache.exists() and not args.recompute:
        d = dict(np.load(cache, allow_pickle=False))
    else:
        d = simulate(args)
        np.savez_compressed(cache, **d)
    plot(d, args.out)


if __name__ == "__main__":
    main()
