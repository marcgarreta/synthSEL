"""Longitudinal timeline: real against synthSEL follow-ups of one ISBI 2015 patient (4-5 visits).

ISBI 2015 gives several consecutive visits per patient, registered to one 1 mm grid, with the
lesions of every visit delineated by two raters. For each step (visit k -> visit k+1) the *real*
new lesions are defined as in the paired test (scripts/evaluation/evaluate_real_change.py, isbi mode): a
lesion of rater 1 at visit k+1, of at least --min-new voxels, marked by rater 2 too, and away
(one voxel) from any lesion of either rater at visit k. synthSEL paints those new lesions on the
*real* visit k (one step ahead: each synthetic visit starts from the previous real visit, so
errors do not accumulate), and the result is compared with the real visit k+1.

Figure: (top) the real visits on one axial slice, with arrows, to show the timeline; (below) one
column per step, zoomed on that step's largest new lesion: previous real visit, real next visit
and synthSEL next visit, with arrows, and the FLAIR MAE inside the new lesions of the step.

    # render (GPU; on a cluster)
    uv run --extra dl python -I scripts/figures/plot_isbi_timeline.py --render-only \
        --raw <isbi>/training --patient training02 --checkpoint runs/inpaint3d/step_120000.pt
    # plot (local)
    uv run --extra viz python -I scripts/figures/plot_isbi_timeline.py --plot-only --patient training02

Renders are saved in data/interim/figure_cache/isbi_timeline_<patient>.npz.
Writes TFM_marcgarretabasora_M3/figures/isbi_timeline.pdf.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "TFM_marcgarretabasora_M3" / "figures"
ZOOM = 40


def render(args, out: Path) -> None:
    import nibabel as nib
    import torch
    from scipy.ndimage import binary_dilation

    from synthsel.data.imaginem import brain_bbox, zscore
    from synthsel.diffusion.inpaint import load_model, render_step_diffusion
    from synthsel.dynamics.evolution import EvolutionStep, LesionChange, components
    from synthsel.synthesis.copy_paste import STRUCT_26

    def load(p: Path) -> np.ndarray:
        return np.asanyarray(nib.load(p).dataobj).astype(np.float32)

    pdir = args.raw / args.patient
    stems = sorted(f.name.replace("_flair_pp.nii", "")
                   for f in (pdir / "preprocessed").glob("*_flair_pp.nii"))
    img = [[load(pdir / "preprocessed" / f"{s}_{m}_pp.nii") for m in ("flair", "mprage")]
           for s in stems]
    masks = [{r: load(pdir / "masks" / f"{s}_mask{r}.nii") > 0.5 for r in (1, 2)} for s in stems]
    brain = np.logical_and.reduce([v[0] != 0 for v in img])  # one brain for every visit
    box = brain_bbox(brain)
    vol = [np.stack([zscore(c, brain)[0][box] for c in v]) for v in img]
    brain = brain[box]
    m = [{r: mk[r][box] & brain for r in (1, 2)} for mk in masks]

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, mcfg = load_model(args.checkpoint, device)
    steps = []
    for k in range(len(stems) - 1):
        before_any = binary_dilation(m[k][1] | m[k][2], STRUCT_26)
        cand, before = components(m[k + 1][1]), components(m[k][1])
        after, changes, new = before.copy(), [], np.zeros_like(brain)
        nid = int(before.max()) + 1
        for c in range(1, cand.max() + 1):
            reg = cand == c
            if reg.sum() < args.min_new or (reg & before_any).any() or not (reg & m[k + 1][2]).any():
                continue
            after[reg] = nid
            changes.append(LesionChange(nid, 1, "new", 0.0, 0.0))
            new |= reg
            nid += 1
        if changes:
            step = EvolutionStep(after, new, np.zeros_like(new), changes)
            synth = render_step_diffusion(model, vol[k], step, brain, mcfg["patch"],
                                          steps=args.ddim_steps, device=device,
                                          seed=args.seed + k, batch=args.batch,
                                          available=(True, True))
            lab = components(new)
            big = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
            cen = np.round(np.argwhere(big).mean(0)).astype(int)
            mae_s = float(np.abs(synth[0][new] - vol[k + 1][0][new]).mean())
            mae_u = float(np.abs(vol[k][0][new] - vol[k + 1][0][new]).mean())
        else:
            synth, cen, mae_s, mae_u = vol[k], None, float("nan"), float("nan")
        steps.append({"new": new, "synth": synth[0], "cen": cen, "mae": (mae_s, mae_u),
                      "n": len(changes), "vox": int(new.sum())})
        print(f"step {k + 1} ({stems[k]} -> {stems[k + 1]}): {len(changes)} new lesions, "
              f"{int(new.sum())} voxels, FLAIR MAE synthSEL {mae_s:.2f}, unchanged {mae_u:.2f}",
              flush=True)

    # timeline slice: the axial slice with the largest brain area (through the ventricles); the
    # new lesions are a few voxels and are shown in the zooms of each step
    zt = int(np.argmax(brain.sum((0, 1))))
    save = {"stems": np.array(stems), "zt": np.array(zt), "brain_zt": brain[:, :, zt]}
    for k, v in enumerate(vol):
        save[f"visit{k}_zt"] = v[0][:, :, zt]
    h = ZOOM // 2
    for k, s in enumerate(steps):
        save[f"step{k}_n"] = np.array(s["n"])
        save[f"step{k}_mae"] = np.array(s["mae"])
        if s["cen"] is None:
            continue
        x, y, z = s["cen"]
        xs = slice(max(0, x - h), max(0, x - h) + ZOOM)
        ys = slice(max(0, y - h), max(0, y - h) + ZOOM)
        save[f"step{k}_z"] = np.array(z)
        save[f"step{k}_prev"] = vol[k][0][xs, ys, z]
        save[f"step{k}_real"] = vol[k + 1][0][xs, ys, z]
        save[f"step{k}_synth"] = s["synth"][xs, ys, z]
        save[f"step{k}_new"] = s["new"][xs, ys, z]
        save[f"step{k}_old"] = (m[k][1] | m[k][2])[xs, ys, z]
        save[f"step{k}_newzt"] = s["new"][:, :, zt]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **save)
    print(f"saved {out}")


def view(a: np.ndarray) -> np.ndarray:
    """Axial slice of the ISBI grid with anterior at the top."""
    return np.flipud(np.rot90(a))


def plot(d: dict, patient: str) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch

    mpl.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42})
    nv = len(d["stems"])
    ns = nv - 1
    w = 17 / 2.54
    fig = plt.figure(figsize=(w, w * 0.98))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.35], hspace=0.16)
    top = gs[0].subgridspec(1, nv, wspace=0.35)
    bot = gs[1].subgridspec(3, ns, wspace=0.55, hspace=0.42)
    brain = d["brain_zt"].astype(bool)
    xs, ys = np.where(brain)
    box = (slice(xs.min(), xs.max() + 1), slice(ys.min(), ys.max() + 1))
    allv = np.concatenate([d[f"visit{k}_zt"][brain] for k in range(nv)])
    lo, hi = np.percentile(allv, [0.5, 99.5])

    def clean(ax):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    def arrow(a, b, xa, ya, xb, yb, color="#444444"):
        fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), coordsA=a.transAxes,
                                       coordsB=b.transAxes, arrowstyle="-|>", lw=1.0,
                                       color=color, mutation_scale=9))

    tops = []
    for k in range(nv):
        ax = fig.add_subplot(top[0, k])
        im = np.where(brain, d[f"visit{k}_zt"], lo)[box]
        ax.imshow(view(im), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        if k > 0 and f"step{k - 1}_newzt" in d and d[f"step{k - 1}_newzt"].any():
            ax.contour(view(d[f"step{k - 1}_newzt"][box].astype(float)), levels=[0.5],
                       colors="#29c5f6", linewidths=0.6)
        ax.set_title(f"Visit {k + 1}" + (" (baseline)" if k == 0 else ""), fontsize=7)
        clean(ax)
        tops.append(ax)
    for a, b in zip(tops, tops[1:]):
        arrow(a, b, 1.03, 0.5, -0.03, 0.5)
    tops[0].set_ylabel("Real visits", fontsize=7)

    rows = ("prev", "real", "synth")
    labels = ("Previous real visit", "Real next visit", "synthSEL next visit")
    for k in range(ns):
        axes = [fig.add_subplot(bot[r, k]) for r in range(3)]
        if f"step{k}_prev" not in d:
            for ax in axes:
                clean(ax)
            axes[1].text(0.5, 0.5, "no new lesion", ha="center", va="center",
                         transform=axes[1].transAxes, color="#888888")
        else:
            for ax, key in zip(axes, rows, strict=True):
                ax.imshow(view(d[f"step{k}_{key}"]), cmap="gray", vmin=lo, vmax=hi,
                          interpolation="nearest")
                ax.contour(view(d[f"step{k}_old"].astype(float)), levels=[0.5],
                           colors="#e8a33d", linewidths=0.6)
                if key != "prev":
                    ax.contour(view(d[f"step{k}_new"].astype(float)), levels=[0.5],
                               colors="#29c5f6", linewidths=0.7)
                clean(ax)
            mae_s, mae_u = d[f"step{k}_mae"]
            axes[2].set_xlabel(f"MAE {mae_s:.2f}\n(unchanged {mae_u:.2f})", fontsize=6,
                               labelpad=2)
            arrow(axes[0], axes[1], 0.5, -0.04, 0.5, 1.04)
            arrow(axes[0], axes[2], 1.04, 0.3, 1.04, 0.7, color="#1f77b4")
        axes[0].set_title(f"Visit {k + 1} $\\rightarrow$ {k + 2}", fontsize=7)
        if k == 0:
            for ax, lab in zip(axes, labels, strict=True):
                ax.set_ylabel(lab, fontsize=6.5)
    fig.text(0.5, 0.06, "cyan: new lesions of the step (real mask, painted by synthSEL); "
             "orange: lesions at the previous visit", ha="center", fontsize=6)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "isbi_timeline.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(ROOT / "data" / "interim" / "figure_cache" / f"isbi_timeline_{patient}.png",
                dpi=200, bbox_inches="tight")
    print(f"wrote {OUT / 'isbi_timeline.pdf'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "isbi2015" / "training")
    ap.add_argument("--patient", default="training02")
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "runs" / "inpaint3d" / "step_120000.pt")
    ap.add_argument("--min-new", type=int, default=10)
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    out = args.out or ROOT / "data" / "interim" / "figure_cache" / f"isbi_timeline_{args.patient}.npz"
    if not args.plot_only:
        render(args, out)
    if not args.render_only:
        plot(dict(np.load(out)), args.patient)


if __name__ == "__main__":
    main()
