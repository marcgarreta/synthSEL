"""Longitudinal example: one ImaginEM test patient, every pair rendered by synthSEL.

For each baseline/follow-up pair of the patient, the *real* new lesions of that pair (label 2) are
painted by synthSEL on that pair's *real* baseline (exactly as in the paired test,
scripts/evaluation/evaluate_real_change.py), and the result is shown next to the real follow-up. Each pair
is rendered on its own baseline: the pairs of a patient are not documented to be consecutive
visits, so nothing is chained from one pair to the next.

Columns (FLAIR, axial slice with the most new-lesion voxels of the pair): real baseline, real
follow-up and synthSEL follow-up on the whole slice, then a zoom of the real and the synthSEL
follow-up around the largest new lesion of the slice. Contours: orange = lesions already at
baseline (label 1), cyan = new lesions (label 2). Under the zoom: FLAIR MAE inside the new
lesions of the whole pair, for synthSEL and for leaving the baseline unchanged.

    uv run --extra dl --extra viz python -I scripts/figures/plot_patient_series.py --patient MSVIS_095

Renders are saved per pair in data/interim/figure_cache/series_<patient>/ (delete a file to
re-render that pair); --render-only renders on a cluster, --plot-only draws them locally.
Writes TFM_marcgarretabasora_M3/figures/patient_series.pdf.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "TFM_marcgarretabasora_M3" / "figures"


def render(args, outdir: Path) -> None:
    """Render every pair of the patient not yet in `outdir` (one .npz per pair, saved at once)."""
    import torch

    from synthsel.data.imaginem import load_cached
    from synthsel.diffusion.inpaint import load_model, render_step_diffusion
    from synthsel.dynamics.evolution import EvolutionStep, LesionChange, components

    names = [n for n in json.loads((args.cache / "splits.json").read_text())["test"]
             if n.rsplit("_", 1)[0] == args.patient]
    if len(names) < 3:
        raise SystemExit(f"{args.patient}: {len(names)} test pairs, need at least 3")
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, mcfg = None, None
    outdir.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(sorted(names)):
        if (outdir / f"{name}.npz").exists():
            print(f"{name}: already rendered", flush=True)
            continue
        if model is None:
            model, mcfg = load_model(args.checkpoint, device)
        p = load_cached(args.cache, name, mmap=False)
        img = p.image.astype(np.float32)
        base, real, seg = img[:2], img[2:], p.seg
        base_lab, new_lab = components(seg == 1), components(seg == 2)
        after, changes = base_lab.copy(), []
        for k in range(1, new_lab.max() + 1):  # as imaginem_pairs in evaluate_real_change.py
            lid = int(base_lab.max()) + k
            after[new_lab == k] = lid
            changes.append(LesionChange(lid, 1, "new", 0.0, 0.0))
        step = EvolutionStep(after, new_lab > 0, np.zeros_like(seg, bool), changes)
        brain = base[0] != 0
        synth = render_step_diffusion(model, base, step, brain, mcfg["patch"],
                                      steps=args.ddim_steps, device=device,
                                      seed=args.seed + i, batch=args.batch,
                                      available=(True, True))
        new = (seg == 2) & brain & (real[0] != 0)
        z = int(np.argmax(new.sum((0, 1))))
        mae_s = float(np.abs(synth[0][new] - real[0][new]).mean())
        mae_u = float(np.abs(base[0][new] - real[0][new]).mean())
        np.savez_compressed(outdir / f"{name}.npz", **{"base": base[0][:, :, z], "real": real[0][:, :, z],
                     "synth": synth[0][:, :, z], "old": (seg == 1)[:, :, z],
                     "new": (seg == 2)[:, :, z], "brain": brain[:, :, z],
                     "mae": np.array([mae_s, mae_u]), "z": np.array(z),
                     "nnew": np.array(int(new_lab.max()))})
        print(f"{name}: {int(new_lab.max())} new lesions, slice {z}, FLAIR MAE in new lesions "
              f"synthSEL {mae_s:.2f}, unchanged {mae_u:.2f}", flush=True)


def zoom_box(mask: np.ndarray, shape, pad: int = 10, least: int = 36):
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    if n > 1:
        mask = lab == 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    xs, ys = np.where(mask)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    half = max(least, xs.max() - xs.min() + 2 * pad, ys.max() - ys.min() + 2 * pad) // 2
    x0 = int(np.clip(cx - half, 0, shape[0] - 2 * half))
    y0 = int(np.clip(cy - half, 0, shape[1] - 2 * half))
    return slice(x0, x0 + 2 * half), slice(y0, y0 + 2 * half)


def plot(data: dict, patient: str) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    mpl.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42})
    names = sorted(data)
    titles = ["Baseline", "Real follow-up", "synthSEL follow-up", "Real (zoom)",
              "synthSEL (zoom)"]
    w = 17 / 2.54
    fig, axes = plt.subplots(len(names), 5, figsize=(w, w / 5 * 1.12 * len(names)),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.18}, squeeze=False)
    for i, name in enumerate(names):
        d = data[name]
        brain = d["brain"].astype(bool)
        xs, ys = np.where(brain)
        box = (slice(xs.min(), xs.max() + 1), slice(ys.min(), ys.max() + 1))
        lo, hi = np.percentile(d["real"][brain], [0.5, 99.5])
        zb = zoom_box(d["new"].astype(bool), brain.shape)

        def show(ax, a, b, contours=True):
            m = np.where(brain, a, lo)[b]
            ax.imshow(np.rot90(m), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            if contours:
                for key, col in (("old", "#e8a33d"), ("new", "#29c5f6")):
                    msk = d[key][b].astype(float)
                    if msk.any():
                        ax.contour(np.rot90(msk), levels=[0.5], colors=col, linewidths=0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

        row = axes[i]
        show(row[0], d["base"], box, contours=False)
        show(row[1], d["real"], box)
        show(row[2], d["synth"], box)
        # mark the zoom on the real follow-up (rot90: (x, y) -> (col x, row W-1-y))
        side = zb[0].stop - zb[0].start
        hh = box[1].stop - box[1].start
        row[1].add_patch(Rectangle((zb[0].start - box[0].start - 0.5,
                                    hh - (zb[1].start - box[1].start + side) - 0.5),
                                   side, side, fill=False, lw=0.7, ec="white"))
        show(row[3], d["real"], zb)
        show(row[4], d["synth"], zb)
        mae_s, mae_u = d["mae"]
        row[4].set_xlabel(f"MAE {mae_s:.2f} (unchanged {mae_u:.2f})", fontsize=6, labelpad=2)
        row[0].set_ylabel(f"pair {name.rsplit('_', 1)[1]}\n{int(d['nnew'])} new lesions",
                          fontsize=6.5)
        if i == 0:
            for ax, t in zip(row, titles, strict=True):
                ax.set_title(t, fontsize=7)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "patient_series.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(ROOT / "data" / "interim" / "figure_cache" / f"series_{patient}.png", dpi=200,
                bbox_inches="tight")
    print(f"wrote {OUT / 'patient_series.pdf'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--patient", default="MSVIS_095")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "interim" / "imaginem_cache")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "inpaint3d" /
                    "step_120000.pt")
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--render-dir", type=Path, default=None,
                    help="one .npz per rendered pair (default data/interim/figure_cache/series_<patient>)")
    ap.add_argument("--render-only", action="store_true", help="render, do not plot (cluster)")
    ap.add_argument("--plot-only", action="store_true", help="plot the pairs already rendered")
    ap.add_argument("--pairs", type=int, default=0, help="plot only the first N pairs (0 = all)")
    args = ap.parse_args()
    outdir = args.render_dir or ROOT / "data" / "interim" / "figure_cache" / f"series_{args.patient}"
    if not args.plot_only:
        render(args, outdir)
    if args.render_only:
        return
    files = sorted(outdir.glob(f"{args.patient}_*.npz"))
    if args.pairs:
        files = files[: args.pairs]
    data = {f.stem: dict(np.load(f)) for f in files}
    plot(data, args.patient)


if __name__ == "__main__":
    main()
