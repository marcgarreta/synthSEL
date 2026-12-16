"""Example figures of lesion synthesis and filling with the synthSEL model, after three papers.

    longitudinal  MSRepaint Fig. 14: the evolution example (same run and cache, so pass the same
               --out name) as rows baseline / follow-up 1 / follow-up 2 and columns T1, FLAIR,
               lesion mask and repainted region, with arrows coloured by kind of change.
    evolution  MSRepaint Fig. 12 (Zhang J. et al., 2025): lesion evolution over two follow-ups on
               one real baseline. t1: two new lesions (synthesis) and one small lesion that
               disappears (filling); t2: a lesion grows (synthesis of a shell), another shrinks
               (filling of a shell) and one of the new lesions grows. MSRepaint drew cubes and
               spheres on a healthy brain; here the baseline is a real ImaginEM test scan and the
               new lesions have the shapes of real lesions of training patients.
    kamraoui   Kamraoui et al. (2022) Fig. 4: two synthetic time points from a single scan. Some
               lesions are filled (absent at t0) and new ones are painted (present at t1); both
               are new lesions between t0 and t1. Each time point then gets the per-scan
               augmentation of the new-lesion test (intensity, bias field, blur, noise; no flips
               or shift here, for display).
    sel        Zamzam et al. (2025) Fig. 1: the steps of SEL-like growth of one lesion in
               partial-volume mode: the border moves out by D_t (a fraction of a voxel), each
               voxel gets a lesion fraction f_t, the final rim is painted once as lesion and each
               time point blends it by f_t.

Diffusion runs once per figure and its result is cached in data/interim/figure_cache; plotting reruns read it.

    uv run --extra viz python -I scripts/figures/plot_synthesis_examples.py evolution \
        --checkpoint runs/inpaint3d_1mm/step_120000.pt --cache data/interim/imaginem_cache_1mm \
        --pair FIS_005_01 --out TFM_marcgarretabasora_M3/figures/evolution_example
    uv run --extra viz python -I scripts/figures/plot_synthesis_examples.py longitudinal \\
        --pair MSVIS_151_04 --out TFM_marcgarretabasora_M3/figures/longitudinal_MSVIS_151_04
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label

from synthsel.dynamics.evolution import coverage, grow, place_blob, shrink
from synthsel.segmentation.newlesion import _bias_field
from synthsel.synthesis.copy_paste import STRUCT_26

COL = {"stable": "#bdbdbd", "new": "#2ca25f", "grow": "#fd8d3c", "shrink": "#807dba",
       "gone": "#3182bd"}


# --- data and model ------------------------------------------------------------------------
def load_pair(cache: Path, pair: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    img = np.load(cache / pair / "image.npy").astype(np.float32)[:2]  # baseline FLAIR, T1
    seg = np.load(cache / pair / "seg.npy")
    spacing = tuple(json.loads((cache / pair / "meta.json").read_text())["spacing"])
    brain = (img[0] != 0) | (img[1] != 0)
    return img, seg == 1, brain, spacing


class Painter:
    def __init__(self, checkpoint: Path, steps: int, seed: int):
        import torch

        from synthsel.diffusion.inpaint import load_model

        self.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
        self.model, cfg = load_model(checkpoint, self.device)
        self.size, self.steps, self.seed = cfg["patch"], steps, seed

    def __call__(self, img: np.ndarray, region: np.ndarray, lesion: np.ndarray,
                 brain: np.ndarray) -> np.ndarray:
        from synthsel.diffusion.inpaint import inpaint_regions

        region = region & brain
        out = inpaint_regions(self.model, img, region, lesion & region, self.size,
                              steps=self.steps, seed=self.seed, device=self.device, batch=4)
        out[:, ~brain] = 0
        return out


def lesions_on_slice(lesions: np.ndarray, z: int) -> list[tuple[int, int, np.ndarray]]:
    """(id, voxels on slice z, component mask) of the lesions crossing slice z, largest first."""
    lab, n = label(lesions, structure=STRUCT_26)
    out = [(i, int((lab[:, :, z] == i).sum()), lab == i) for i in range(1, n + 1)]
    return sorted([o for o in out if o[1] > 0], key=lambda o: -o[1])


def tissue(img: np.ndarray, brain: np.ndarray, lesions: np.ndarray) -> np.ndarray:
    """Where a new lesion may go: brain, not CSF (FLAIR z > -0.5), away from lesions."""
    near = binary_dilation(lesions, STRUCT_26, iterations=3)
    return brain & (img[0] > -0.5) & ~near & (distance_transform_edt(brain) > 6)


def real_shapes(cache: Path, n: int, seed: int) -> list[np.ndarray]:
    from synthsel.dynamics.bank import LesionBank

    donors = json.loads((cache / "splits.json").read_text())["train"]
    bank = LesionBank(str(cache), donors, max_lesions=200, min_mm3=60, max_mm3=300, seed=seed)
    rng = np.random.default_rng(seed)
    return [bank.items[i].mask for i in rng.choice(len(bank), n, replace=False)]


def place_on_slice(shape: np.ndarray, allowed: np.ndarray, z: int, rng: np.random.Generator,
                   near: tuple[int, int] | None = None) -> np.ndarray | None:
    """Place a lesion shape so that it crosses slice z (and, if given, lies near `near`)."""
    slab = np.zeros_like(allowed)
    dz = shape.shape[2]
    slab[:, :, max(z - dz + 2, 0): z + 2] = True
    if near is not None:
        xx, yy = np.ogrid[: allowed.shape[0], : allowed.shape[1]]
        slab &= (((xx - near[0]) ** 2 + (yy - near[1]) ** 2) < 30 ** 2)[:, :, None]
    for _ in range(50):
        sl = place_blob(shape, allowed & slab, rng, tries=400)
        if sl is None:
            continue
        m = np.zeros_like(allowed)
        m[sl] = shape
        if m[:, :, z].sum() >= 4:
            return m
    return None


def crop_box(masks: list[np.ndarray], z: int, brain: np.ndarray, half: int = 45
             ) -> tuple[slice, slice]:
    xs, ys = np.nonzero(np.any([m[:, :, z] for m in masks], axis=0))
    cx, cy = int(xs.mean()), int(ys.mean())
    cx = min(max(cx, half), brain.shape[0] - half)
    cy = min(max(cy, half), brain.shape[1] - half)
    return slice(cx - half, cx + half), slice(cy - half, cy + half)


def show(ax, img2d, box, vmin=-2.0, vmax=3.5):
    ax.imshow(np.rot90(img2d[box]), cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])


def outline(ax, mask2d, box, color, ls="-", lw=1.0):
    m = np.rot90(mask2d[box])
    if m.any():
        ax.contour(m, levels=[0.5], colors=color, linewidths=lw, linestyles=ls)


def save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"wrote {out}.pdf/.png")


# --- MSRepaint Fig. 12 ---------------------------------------------------------------------
def evolution_data(args: argparse.Namespace):
    """Run (once) and load the two synthetic follow-ups of the evolution example."""
    cachef = cache_path(args.out)
    if not cachef.exists():
        img, les, brain, spacing = load_pair(args.cache, args.pair)
        on = {z: lesions_on_slice(les, z) for z in range(les.shape[2])}
        z = max(on, key=lambda k: len([o for o in on[k] if o[1] > 15]))  # most lesions
        cand = on[z]
        grow_m, shrink_m = cand[0][2], cand[1][2]
        small = [o for o in cand[2:] if o[2].sum() < 150]
        gone_m = (small or cand[2:])[0][2]
        rng = np.random.default_rng(args.seed)
        allowed = tissue(img, brain, les)
        cx, cy = np.argwhere(grow_m[:, :, z]).mean(0).astype(int)
        new = []
        for shp in real_shapes(args.cache, 6, args.seed):
            m = place_on_slice(shp, allowed & ~binary_dilation(np.any(new, axis=0) if new else
                                                               np.zeros_like(les), STRUCT_26, 3),
                               z, rng, near=(cx, cy))
            if m is not None:
                new.append(m)
            if len(new) == 2:
                break
        new1, new2 = new
        painter = Painter(args.checkpoint, args.steps, args.seed)
        # t1: two new lesions (R = lesion + 1 voxel, L = lesion), one lesion filled (L = empty)
        margin = binary_dilation(new1 | new2, STRUCT_26) & ~les
        gone_r = binary_dilation(gone_m, STRUCT_26) & ~(les & ~gone_m)
        t1 = painter(img, margin | gone_r, new1 | new2, brain)
        les1 = (les & ~gone_m) | new1 | new2
        # t2: one lesion grows 1.5 mm, one shrinks 1 mm, the first new lesion grows 1 mm
        free = brain & ~binary_dilation(les1, STRUCT_26)
        rim_a = grow(grow_m, 1.5, spacing, brain & ~(les1 & ~grow_m)) & ~grow_m
        rim_a &= ~binary_dilation(les1 & ~grow_m, STRUCT_26)
        rim_n = grow(new1, 1.0, spacing, free | new1) & ~new1
        kept = shrink(shrink_m, 1.0, spacing)
        removed = shrink_m & ~kept
        t2 = painter(t1, rim_a | rim_n | removed, rim_a | rim_n, brain)
        les2 = (les1 & ~removed) | rim_a | rim_n
        np.savez_compressed(cachef, t0=img, t1=t1, t2=t2, les0=les, les1=les1, les2=les2,
                            z=z, grow=grow_m, shrink=shrink_m, gone=gone_m, new1=new1,
                            new2=new2, rim_a=rim_a, rim_n=rim_n, removed=removed, brain=brain)
    return np.load(cachef)


def evolution(args: argparse.Namespace) -> None:
    d = evolution_data(args)
    z = int(d["z"])
    box = crop_box([d["grow"], d["shrink"], d["gone"], d["new1"], d["new2"]], z, d["brain"],
                   half=48)
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.9))
    stages = [("$t_0$: real baseline", d["t0"]), ("$t_1$: 2 new lesions, 1 filled", d["t1"]),
              ("$t_2$: growth, shrinkage, growth\nof a new lesion", d["t2"])]
    for j, (title, im) in enumerate(stages):
        for i, c in enumerate(("FLAIR", "T1")):
            ax = axes[i, j]
            show(ax, im[i][:, :, z], box, vmin=-2.0 if i == 0 else -3.0, vmax=3.5 if i == 0
                 else 2.0)
            if i == 0:
                ax.set_title(title, fontsize=8.5)
            if j == 0:
                ax.set_ylabel(c, fontsize=9)
    # change marks on the FLAIR row: what changed into that time point
    a = axes[0]
    outline(a[1], d["new1"][:, :, z] | d["new2"][:, :, z], box, COL["new"], lw=0.8)
    outline(a[1], d["gone"][:, :, z], box, COL["gone"], "--", 0.9)
    outline(a[2], d["rim_a"][:, :, z] | d["grow"][:, :, z], box, COL["grow"], lw=0.8)
    outline(a[2], d["rim_n"][:, :, z] | d["new1"][:, :, z], box, COL["grow"], lw=0.8)
    outline(a[2], d["removed"][:, :, z] | d["shrink"][:, :, z], box, COL["shrink"], "--", 0.9)
    fig.legend(handles=[Patch(color=COL["new"], label="new lesion (synthesis)"),
                        Patch(color=COL["gone"], label="disappearing lesion (filling)"),
                        Patch(color=COL["grow"], label="growth (synthesis of a shell)"),
                        Patch(color=COL["shrink"], label="shrinkage (filling of a shell)")],
               loc="lower center", ncol=2, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, args.out)


# --- MSRepaint Fig. 14 ---------------------------------------------------------------------
def longitudinal(args: argparse.Namespace) -> None:
    """The evolution example (same diffusion run and cache) after MSRepaint Fig. 14, with a zoom
    so that small lesions and 1 mm shells are visible. Rows: baseline / follow-up 1 / follow-up
    2. Columns: whole FLAIR slice (zoom box in yellow), FLAIR and T1 zoomed, the lesion mask
    M_target with the repainted region M_repaint outlined, and FLAIR minus the previous time
    point. Arrows on the FLAIR zoom mark each change, coloured by kind."""
    from matplotlib.colors import ListedColormap

    d = evolution_data(args)
    z = int(d["z"])
    les0, new1, new2, gone = d["les0"], d["new1"], d["new2"], d["gone"]
    rep1 = (binary_dilation(new1 | new2, STRUCT_26) & ~les0) | (
        binary_dilation(gone, STRUCT_26) & ~(les0 & ~gone))
    rep2 = d["rim_a"] | d["rim_n"] | d["removed"]
    brain = d["brain"]
    changed = [new1, new2, gone, d["grow"], d["shrink"]]
    # square zoom around every change on the slice, with a margin so arrows stay inside
    cx, cy = np.nonzero(np.any([m[:, :, z] for m in changed], axis=0))
    half = max(28, int(max(np.ptp(cx), np.ptp(cy)) / 2) + 14)
    half = min(half, min(brain.shape[:2]) // 2)  # changes spread over the brain: whole slice
    mx, my = (cx.min() + cx.max()) // 2, (cy.min() + cy.max()) // 2
    mx = min(max(mx, half), brain.shape[0] - half)
    my = min(max(my, half), brain.shape[1] - half)
    box = (slice(mx - half, mx + half), slice(my - half, my + half))
    xs, ys = np.nonzero(brain[:, :, z])
    whole = (slice(max(xs.min() - 3, 0), xs.max() + 4), slice(max(ys.min() - 3, 0), ys.max() + 4))
    arrows = {1: [(new1, "new"), (new2, "new"), (gone, "gone")],
              2: [(d["rim_a"] | d["grow"], "grow"), (d["rim_n"] | new1, "grow"),
                  (d["shrink"], "shrink")]}
    ims = [d["t0"], d["t1"], d["t2"]]
    rows = [("Baseline\n(real scan)", les0, None),
            ("Follow-up 1\n(new lesions,\none filled)", d["les1"], rep1),
            ("Follow-up 2\n(growth,\nshrinkage)", d["les2"], rep2)]
    sl = lambda v, b: np.rot90(v[:, :, z][b].astype(np.float32))  # noqa: E731
    # requested change into each follow-up, drawn as outlines (colour = kind, dashed = removed)
    outlines = {1: [(new1 | new2, "new", "-"), (gone, "gone", "--")],
                2: [(d["rim_a"], "grow", "-"), (d["rim_n"], "grow", "-"),
                    (d["removed"], "shrink", "--")]}
    hx = box[1].stop - box[1].start
    fig, axes = plt.subplots(3, 4, figsize=(8.6, 6.6), gridspec_kw=dict(hspace=0.06,
                                                                         wspace=0.05))
    for i, (name, mt, mr) in enumerate(rows):
        im = ims[i]
        fl = np.where(brain, im[0], -10.0)
        t1 = np.where(brain, im[1], -10.0)
        ax = axes[i]
        ax[0].imshow(sl(fl, whole), cmap="gray", vmin=-1.5, vmax=2.5)
        x0, y0 = box[0].start - whole[0].start, box[1].start - whole[1].start
        ny = whole[1].stop - whole[1].start
        ax[0].add_patch(Rectangle((x0, ny - (y0 + hx)), box[0].stop - box[0].start, hx,
                                  fill=False, ec="#ffd92f", lw=1.0))
        ax[1].imshow(sl(fl, box), cmap="gray", vmin=-1.5, vmax=2.5)
        ax[2].imshow(sl(t1, box), cmap="gray", vmin=-3.0, vmax=2.0)
        ax[3].imshow(sl(fl, box), cmap="gray", vmin=-1.5, vmax=2.5)
        if i == 0:
            ax[3].contour(sl(les0, box), levels=[0.5], colors="#ffd92f", linewidths=1.0)
        else:
            diff = sl(np.where(brain, im[0] - ims[i - 1][0], 0.0), box)
            heat = np.ma.masked_where(np.abs(diff) < 0.15, diff)
            hm = ax[3].imshow(heat, cmap="RdBu_r", vmin=-1.5, vmax=1.5, alpha=0.85)
            for mask, kind, ls in outlines[i]:
                m2 = sl(mask, box)
                if m2.any():
                    ax[3].contour(m2, levels=[0.5], colors=COL[kind], linewidths=1.1,
                                  linestyles=ls)
        ax[0].set_ylabel(name, fontsize=8)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
    for j, t in enumerate(["FLAIR", "FLAIR (zoom)", "T1 (zoom)",
                           "FLAIR change vs previous scan\n(outlines: requested change)"]):
        axes[0, j].set_title(t, fontsize=8.5)
    axes[0, 3].text(0.5, -0.04, "yellow: real lesions", transform=axes[0, 3].transAxes,
                    ha="center", va="top", fontsize=7)
    cax = fig.add_axes([0.92, 0.38, 0.012, 0.22])
    cb = fig.colorbar(hm, cax=cax)
    cb.set_label("z-units", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.legend(handles=[Patch(color=COL["new"], label="appearance (synthesis)"),
                        Patch(color=COL["gone"], label="disappearance (filling)"),
                        Patch(color=COL["grow"], label="growth (synthesis of a shell)"),
                        Patch(color=COL["shrink"], label="shrinkage (filling of a shell)")],
               loc="lower center", ncol=2, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.09, right=0.9)
    save(fig, args.out)

# --- Kamraoui Fig. 4 -----------------------------------------------------------------------
def augment(img: np.ndarray, brain: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Per time point, as rescan_augment of the new-lesion test (no flips or shift)."""
    x = gaussian_filter(img, rng.uniform(0.0, 0.7))
    x = x * _bias_field(x.shape, rng, rng.uniform(0.05, 0.1))
    x = x * (1 + rng.uniform(-0.1, 0.1)) + rng.uniform(-0.1, 0.1)
    x = x + rng.normal(0.0, rng.uniform(0.05, 0.15), x.shape)
    return np.where(brain, x, 0.0)


def kamraoui(args: argparse.Namespace) -> None:
    cachef = cache_path(args.out)
    if not cachef.exists():
        img, les, brain, spacing = load_pair(args.cache, args.pair)
        on = {z: lesions_on_slice(les, z) for z in range(les.shape[2])}
        z = max(on, key=lambda k: len([o for o in on[k] if 15 < o[1] and o[2].sum() < 600]))
        removed = [o[2] for o in on[z] if 15 < o[1] and o[2].sum() < 600][:2]
        gone = np.any(removed, axis=0)
        rng = np.random.default_rng(args.seed)
        allowed = tissue(img, brain, les)
        cx, cy = np.argwhere(gone[:, :, z]).mean(0).astype(int)
        added = []
        for shp in real_shapes(args.cache, 6, args.seed + 1):
            m = place_on_slice(shp, allowed & ~binary_dilation(np.any(added, axis=0) if added
                                                               else np.zeros_like(les),
                                                               STRUCT_26, 3), z, rng,
                               near=(cx, cy))
            if m is not None:
                added.append(m)
            if len(added) == 2:
                break
        new = np.any(added, axis=0)
        painter = Painter(args.checkpoint, args.steps, args.seed)
        t0 = painter(img, binary_dilation(gone, STRUCT_26) & ~(les & ~gone), np.zeros_like(les),
                     brain)
        t1 = painter(img, binary_dilation(new, STRUCT_26) & ~les, new, brain)
        rng = np.random.default_rng(args.seed + 7)
        a0 = augment(t0[0], brain, rng)
        a1 = augment(t1[0], brain, rng)
        np.savez_compressed(cachef, s=img, t0=t0, t1=t1, a0=a0, a1=a1, les=les, gone=gone,
                            new=new, z=z, brain=brain)
    d = np.load(cachef)
    z = int(d["z"])
    box = crop_box([d["gone"], d["new"]], z, d["brain"], half=48)
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.6))
    panels = [("Single real scan", d["s"][0]), ("$t_0$: lesions filled", d["t0"][0]),
              ("$t_1$: lesions painted", d["t1"][0]), ("$t_0$ augmented", d["a0"]),
              ("$t_1$ augmented", d["a1"])]
    for ax, (t, im) in zip(axes, panels, strict=False):
        show(ax, im[:, :, z], box)
        ax.set_title(t, fontsize=8.5)

    def boxes(ax, m, color):
        lab, n = label(np.rot90(m[:, :, z][box]))
        for i in range(1, n + 1):
            r, c = np.nonzero(lab == i)
            ax.add_patch(Rectangle((c.min() - 3, r.min() - 3), c.ptp() + 6, r.ptp() + 6,
                                   fill=False, ec=color, ls="--", lw=1.0))

    boxes(axes[1], d["gone"], "#fd8d3c")
    boxes(axes[2], d["new"], "#2ca25f")
    gt = (d["gone"] | d["new"])[:, :, z]
    axes[5].imshow(np.rot90(gt[box]), cmap="gray", vmin=0, vmax=1)
    axes[5].set_title("New lesions $t_0\\to t_1$\n(ground truth)", fontsize=8.5)
    axes[5].set_xticks([])
    axes[5].set_yticks([])
    fig.legend(handles=[Patch(fill=False, ec="#fd8d3c", ls="--", label="filled (absent at $t_0$)"),
                        Patch(fill=False, ec="#2ca25f", ls="--", label="painted (new at $t_1$)")],
               loc="lower center", ncol=2, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, args.out)


# --- Zamzam Fig. 1 -------------------------------------------------------------------------
def sel(args: argparse.Namespace) -> None:
    cachef = cache_path(args.out)
    steps, p = 3, args.grow_pct / 100
    if not cachef.exists():
        img, les, brain, spacing = load_pair(args.cache, args.pair)
        lab, n = label(les, structure=STRUCT_26)
        vols = np.bincount(lab.ravel())
        ids = [i for i in range(1, n + 1) if 150 <= vols[i] <= 800]
        lesion = lab == ids[np.argmax([vols[i] for i in ids])] if ids else lab == vols[1:].argmax() + 1
        others = les & ~lesion
        allowed = brain & ~binary_dilation(others, STRUCT_26)
        dist = np.where(allowed, distance_transform_edt(~lesion, sampling=spacing), np.inf)
        h, v, v0 = float(np.mean(spacing)), float(np.prod(spacing)), float(lesion.sum() *
                                                                              np.prod(spacing))
        fr, disp = [], []
        for t in range(1, steps + 1):
            target = v0 * (1 + p) ** t
            lo, hi = 0.0, 5.0
            for _ in range(40):  # bisection on the border displacement D_t
                mid = (lo + hi) / 2
                vol = v0 + coverage(dist, mid, h)[~lesion].sum() * v
                lo, hi = (mid, hi) if vol < target else (lo, mid)
            disp.append((lo + hi) / 2)
            fr.append(np.where(lesion, 0.0, coverage(dist, disp[-1], h)).astype(np.float32))
        rim = fr[-1] > 0
        painter = Painter(args.checkpoint, args.steps, args.seed)
        painted = painter(img, rim, rim, brain)  # the final rim painted once as lesion
        series = [img] + [np.where(rim, (1 - f) * img + f * painted, img) for f in fr]
        np.savez_compressed(cachef, series=np.stack(series), fr=np.stack(fr), lesion=lesion,
                            disp=np.array(disp), brain=brain, v0=v0)
    d = np.load(cachef)
    series, fr = d["series"], d["fr"]
    z = int(np.argmax(d["lesion"].sum((0, 1))))  # the slice through the middle of the lesion
    box = crop_box([d["lesion"]], z, d["brain"], half=16)
    fig, axes = plt.subplots(3, steps + 1, figsize=(8.2, 6.4))
    for t in range(steps + 1):
        show(axes[0, t], series[t][0][:, :, z], box)
        outline(axes[0, t], d["lesion"][:, :, z], box, "#7f2704", lw=0.8)
        vol = float(d["v0"]) * (1 + p) ** t
        axes[0, t].set_title(f"$t_{t}$: {vol:.0f} mm$^3$" + ("" if t == 0 else
                             f"\n$D_{t}$ = {d['disp'][t - 1]:.2f} mm"), fontsize=8.5)
        if t == 0:
            axes[1, t].axis("off")
            axes[2, t].axis("off")
            continue
        im = axes[1, t].imshow(np.rot90(fr[t - 1][:, :, z][box]), cmap="magma", vmin=0, vmax=1)
        outline(axes[1, t], d["lesion"][:, :, z], box, "#ffffff", lw=0.6)
        diff = series[t][0][:, :, z] - series[0][0][:, :, z]
        axes[2, t].imshow(np.rot90(diff[box]), cmap="RdBu_r", vmin=-1.5, vmax=1.5)
        for a in (axes[1, t], axes[2, t]):
            a.set_xticks([])
            a.set_yticks([])
    axes[0, 0].set_ylabel("FLAIR", fontsize=9)
    axes[1, 1].set_ylabel("lesion fraction $f_t$", fontsize=9)
    axes[2, 1].set_ylabel("FLAIR $t - t_0$", fontsize=9)
    fig.colorbar(im, ax=axes[1, 1:], fraction=0.025, pad=0.02)
    fig.suptitle(f"Partial-volume growth of {args.grow_pct:.0f} % of the volume per step",
                 fontsize=9.5)
    save(fig, args.out)


def cache_path(out: Path) -> Path:
    """Intermediate arrays (derived from patient data) stay under data/, out of the thesis."""
    p = Path("data/interim/figure_cache") / f"{out.name}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("figure", choices=["evolution", "longitudinal", "kamraoui", "sel"])
    ap.add_argument("--checkpoint", type=Path, default=Path("runs/inpaint3d_1mm/step_120000.pt"))
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache_1mm"))
    ap.add_argument("--pair", default="FIS_005_01", help="an ImaginEM test pair")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100, help="DDIM steps")
    ap.add_argument("--grow-pct", type=float, default=15.0, help="sel: volume growth per step")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    test = json.loads((args.cache / "splits.json").read_text())["test"]
    if args.pair not in test:
        raise SystemExit(f"{args.pair} is not an ImaginEM test pair")
    {"evolution": evolution, "longitudinal": longitudinal, "kamraoui": kamraoui,
     "sel": sel}[args.figure](args)


if __name__ == "__main__":
    main()
