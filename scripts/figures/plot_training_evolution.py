"""Training evolution of the inpainting model: repainted lesions over training and the loss.

(A) Three validation ImaginEM follow-ups with a new lesion (rows). Columns: the real image
    (target), the region R (red) with the lesion mask L (green), and the same region repainted by
    the checkpoints saved during training (60k, 80k, 100k and 120k steps), 100 DDIM steps, the
    same seed. R = the lesion plus a 2-voxel margin, L = the lesion (the `lesion` kind of
    region). The layout follows the lesion-inpainting evolution of Ramio i Comas (2025), Fig. 22.
(B) Training loss (moving average) and validation loss of the same run.

    uv run --extra dl --extra viz python -I scripts/figures/plot_training_evolution.py \
        --runs runs/inpaint3d --out figures/training_evolution
    (--replot redraws from <out>.npz without the model)
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RCOL, LCOL = "#d62728", "#1b9e77"
STEPS = (60000, 80000, 100000, 120000)


def compute(args) -> dict:
    import torch
    from monai.networks.schedulers import DDIMScheduler
    from scipy.ndimage import binary_dilation

    import synthsel.diffusion.patches as P
    from synthsel.data.imaginem import load_cached
    from synthsel.diffusion.ddpm import SCHEDULE
    from synthsel.diffusion.inpaint import load_model
    from synthsel.dynamics.evolution import components
    from synthsel.synthesis.copy_paste import STRUCT_26

    size = 96
    val = json.loads((args.cache / "splits.json").read_text())["val"]
    chosen, seen = [], set()
    for name in val:  # three validation pairs of different patients with a mid-sized new lesion
        patient = name.rsplit("_", 1)[0]
        if patient in seen:
            continue
        pair = load_cached(args.cache, name, mmap=False)
        comps = components(np.asarray(pair.seg) == 2)
        if comps.max() == 0:
            continue
        cnt = np.bincount(comps.ravel())[1:]
        ok = np.where((cnt >= 250) & (cnt <= 900))[0]
        if len(ok):
            seen.add(patient)
            chosen.append((name, int(ok[np.argmax(cnt[ok])]) + 1))
        if len(chosen) == 3:
            break
    cases = []
    for name, lid in chosen:
        pair = load_cached(args.cache, name, mmap=False)
        image = np.asarray(pair.image[list(P.TIMEPOINTS["followup"])], np.float32)
        comps = components(np.asarray(pair.seg) == 2)
        cen = np.round(np.argwhere(comps == lid).mean(0)).astype(int)
        y = P.crop(image, cen, size)
        les = P.crop(comps == lid, cen, size)
        reg = binary_dilation(les, STRUCT_26, iterations=2) & (y[0] != 0)
        cases.append((name, y, les, reg))
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    out = {"names": np.array([c[0] for c in cases]), "steps": np.array(STEPS)}
    for k, (name, y, les, reg) in enumerate(cases):
        zi = int(np.argmax(les.sum((0, 1))))
        out[f"target_{k}"] = y[0, :, :, zi]
        out[f"L_{k}"] = les[:, :, zi]
        out[f"R_{k}"] = reg[:, :, zi]
    for step in STEPS:
        model, cfg = load_model(args.runs / f"step_{step:06d}.pt", device)
        sched = DDIMScheduler(num_train_timesteps=model.T, **SCHEDULE)
        sched.set_timesteps(100, device=device)
        ts = list(sched.timesteps)
        for k, (name, y, les, reg) in enumerate(cases):
            zi = int(np.argmax(les.sum((0, 1))))
            y_t = torch.from_numpy(y[None]).float().to(device)
            r = torch.from_numpy(reg[None, None].astype(np.float32)).to(device)
            le = torch.from_numpy(les[None, None].astype(np.float32)).to(device)
            av = torch.ones(1, model.C, device=device)
            gen = torch.Generator(device=device).manual_seed(0)
            with torch.no_grad():
                cond = model.condition(y_t, r, le, av)
                x = torch.randn(y_t.shape, device=device, generator=gen)
                for i, t in enumerate(ts):
                    v = model.net(torch.cat([x, cond], 1), torch.full((1,), int(t), device=device))
                    x, _ = sched.step(v, int(t), x, eta=0.0, generator=gen)
                    if i < len(ts) - 1:
                        nz = torch.randn(y_t.shape, device=device, generator=gen)
                        tn = torch.full((1,), int(ts[i + 1]), device=device, dtype=torch.long)
                        x = r * x + (1 - r) * sched.add_noise(y_t, nz, tn)
                o = (r * x + (1 - r) * y_t)[0, 0, :, :, zi].float().cpu().numpy()
            out[f"out_{k}_{step}"] = o
            print(step, name, flush=True)
        del model
    return out


def loss_curves(log: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import csv

    rows = list(csv.DictReader(open(log)))
    st = np.array([int(r["step"]) for r in rows])
    tr = np.array([float(r["loss"]) for r in rows])
    vs = np.array([int(r["step"]) for r in rows if r["val_loss"]])
    vl = np.array([float(r["val_loss"]) for r in rows if r["val_loss"]])
    k = 25  # moving average of 2,500 steps (a point every 100)
    ma = np.convolve(tr, np.ones(k) / k, mode="valid")
    return st, ma, vs, vl


def plot(d: dict, log: Path, out: Path) -> None:
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(6.3, 3.5))
    n = len(d["names"])
    ncol = 2 + len(STEPS)
    left, right_a, top, bottom = 0.01, 0.70, 0.92, 0.10
    gap = 0.004
    w = (right_a - left - gap * (ncol - 1)) / ncol
    h = (top - bottom - 0.02 * (n - 1)) / n
    lim = (-1.0, 1.29)

    def panel(x, y, a, title=None, row_label=None, last=False):
        ax = fig.add_axes([x, y, w, h])
        return ax

    heads = ["real image", "$R$ and $L$"] + [f"{s // 1000}k steps" for s in STEPS]
    for r in range(n):
        y0 = top - (r + 1) * h - r * 0.02
        tgt, L, R = d[f"target_{r}"], d[f"L_{r}"], d[f"R_{r}"]
        cx, cy = np.round(np.argwhere(R).mean(0)).astype(int)
        half = 24
        x0 = int(np.clip(cx - half, 0, 96 - 2 * half))
        y1 = int(np.clip(cy - half, 0, 96 - 2 * half))
        sl = (slice(x0, x0 + 2 * half), slice(y1, y1 + 2 * half))
        imgs = [tgt, tgt] + [d[f"out_{r}_{s}"] for s in STEPS]
        for c, a in enumerate(imgs):
            ax = fig.add_axes([left + c * (w + gap), y0, w, h])
            ax.imshow(a[sl].T, cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower",
                      interpolation="nearest")
            if c == 1:
                ax.contour(R[sl].T.astype(float), levels=[0.5], colors=RCOL, linewidths=0.7,
                           origin="lower")
                ax.contour(L[sl].T.astype(float), levels=[0.5], colors=LCOL, linewidths=0.7,
                           origin="lower")
            elif c >= 2:
                ax.contour(R[sl].T.astype(float), levels=[0.5], colors=RCOL, linewidths=0.5,
                           origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_linewidth(0.4)
                s_.set_color("0.6")
            if r == 0:
                ax.set_title(heads[c], fontsize=6.5, pad=2)
    fig.text(0.0, 0.5, "validation samples", rotation=90, va="center", ha="left", fontsize=7,
             color="0.3")
    # (B) loss
    st, ma, vs, vl = loss_curves(log)
    axb = fig.add_axes([0.78, 0.20, 0.205, 0.64])
    axb.semilogy(st[len(st) - len(ma):], ma, color="0.25", lw=0.9, label="training")
    axb.semilogy(vs, vl, color="#1f78b4", lw=0.9, marker="o", ms=1.8, label="validation")
    for s in (STEPS[0], STEPS[-1]):
        axb.axvline(s, color="0.6", lw=0.5, ls=":")
    axb.set_xlabel("step", fontsize=6.5)
    axb.set_ylabel("loss", fontsize=6.5)
    axb.tick_params(labelsize=6)
    axb.set_xticks([0, 40000, 80000, 120000])
    axb.set_xticklabels(["0", "40k", "80k", "120k"])
    axb.legend(fontsize=6, frameon=False)
    for s_ in ("top", "right"):
        axb.spines[s_].set_visible(False)
    fig.text(0.01, 0.985, "(A) Repainted lesion over training", fontsize=7.5, fontweight="bold",
             va="top")
    fig.text(0.78, 0.985, "(B) Loss", fontsize=7.5, fontweight="bold", va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    print("saved", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--runs", type=Path, default=Path("runs/inpaint3d"))
    ap.add_argument("--out", type=Path, default=Path("figures/training_evolution"))
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    npz = args.out.with_suffix(".npz")
    if args.replot and npz.exists():
        d = dict(np.load(npz))
    else:
        d = compute(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, **d)
    plot(d, args.runs / "log.csv", args.out)


if __name__ == "__main__":
    main()
