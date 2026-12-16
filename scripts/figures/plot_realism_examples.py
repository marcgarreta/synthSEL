"""Real vs synthetic lesions, like for like, from the crops saved by the evaluation scripts.

Panel A (cross-sectional): held-out real lesions blanked and repainted (evaluate_inpainting.py):
real | naive fill | diffusion. Panel B (longitudinal): a real change mask rendered on the real
baseline (evaluate_real_change.py): baseline | real follow-up | heuristic | diffusion. Examples
are not hand-picked: panel A shows the first three saved regions, panel B the first saved region
of each type (ImaginEM new lesion; Open MS new and enlarging lesion). Every image of a row shares
the intensity window of its real image; the number under each synthetic image is its FLAIR MAE
against the real image inside the region (z-units).

    uv run --extra viz python -I scripts/figures/plot_realism_examples.py \
        --inpainting results/inpainting_final120k \
        --real-change results/real_change_step_120000 --out figures/realism_examples
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RCOL = "#e41a1c"


def first_of_kinds(folder: Path, kinds: list[str]) -> dict[str, int]:
    """Index (in examples.npz) of the first saved region of each kind."""
    order = []
    for r in csv.DictReader(open(folder / "per_region.csv")):
        key = (r["pair"], r["region"])
        if not order or order[-1][0] != key:
            if key not in [o[0] for o in order]:
                order.append((key, r["kind"]))
    out = {}
    for i, (_, kind) in enumerate(order):
        if kind in kinds and kind not in out:
            out[kind] = i
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inpainting", type=Path, default=Path("results/inpainting_final120k"))
    ap.add_argument("--real-change", type=Path, default=Path("results/real_change_step_120000"))
    ap.add_argument("--out", type=Path, default=Path("figures/realism_examples"))
    args = ap.parse_args()

    # ---- panel A: inpainting of held-out real lesions (first three saved regions)
    a = np.load(args.inpainting / "examples.npz")
    rows_a = []
    for i in range(3):
        reg = a["region"][i]
        z = int(round(np.argwhere(reg)[:, 2].mean()))
        rows_a.append(
            {
                "real": a["real"][i, 0, :, :, z],
                "naive": a["naive"][i, 0, :, :, z],
                "diffusion": a["diffusion"][i, 0, :, :, z],
                "reg": reg[:, :, z],
                "reg3": reg,
                "vol": (a["real"][i, 0], a["naive"][i, 0], a["diffusion"][i, 0]),
            }
        )

    # ---- panel B: real changes rendered on the real baseline
    rows_b = []
    for ds, kind, label in (
        ("imaginem", "new", "ImaginEM, new"),
        ("openms", "new", "Open MS, new"),
        ("openms", "enlarging", "Open MS, enlarging"),
    ):
        folder = args.real_change / ds
        idx = first_of_kinds(folder, [kind])[kind]
        c = np.load(folder / "examples.npz")["crops"][idx].astype(np.float32)
        z = c.shape[-1] // 2
        flip = ds == "openms"  # Open MS is loaded in RAS, ImaginEM in LAS: same display side
        rows_b.append({"label": label, "vols": c, "z": z, "flip": flip})

    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(7.2, 3.55))
    gs = fig.add_gridspec(
        3,
        8,
        width_ratios=[1, 1, 1, 0.18, 1, 1, 1, 1],
        wspace=0.04,
        hspace=0.18,
        left=0.065,
        right=0.995,
        top=0.86,
        bottom=0.03,
    )

    def show(ax, img, lim, reg=None, flip=False, note=None):
        sl = np.rot90(img[::-1] if flip else img)
        sl = np.where(sl == 0, lim[0], sl)  # z-scored background is 0: show it as black
        ax.imshow(sl, cmap="gray", vmin=lim[0], vmax=lim[1], interpolation="nearest")
        if reg is not None and reg.any():
            r = np.rot90(reg[::-1] if flip else reg).astype(float)
            ax.contour(r, levels=[0.5], colors=RCOL, linewidths=0.6)
        if note is not None:
            ax.text(
                0.97,
                0.04,
                note,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 1, "edgecolor": "none"},
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)

    def mae(x, y, m):
        return float(np.abs(x[m] - y[m]).mean())

    for r, row in enumerate(rows_a):
        vals = row["real"][row["real"] != 0]
        lim = np.percentile(vals, [1, 99.5])
        real3, naive3, diff3 = row["vol"]
        for c, key in enumerate(("real", "naive", "diffusion")):
            ax = fig.add_subplot(gs[r, c])
            note = None if key == "real" else f"MAE {mae(row['vol'][c], real3, row['reg3']):.2f}"
            show(ax, row[key], lim, row["reg"] if key == "real" else None, note=note)
            if r == 0:
                ax.set_title(
                    {"real": "real lesion", "naive": "naive fill", "diffusion": "diffusion"}[key],
                    fontsize=7.5,
                )
        fig.axes[-3].set_ylabel(f"lesion {r + 1}", fontsize=7)

    for r, row in enumerate(rows_b):
        v, z, flip = row["vols"], row["z"], row["flip"]
        reg = v[4, :, :, z] > 0.5
        reg3 = v[4] > 0.5
        vals = v[1, :, :, z][v[1, :, :, z] != 0]
        lim = np.percentile(vals, [1, 99.5])
        names = ("baseline", "real follow-up", "heuristic", "diffusion")
        for c in range(4):
            ax = fig.add_subplot(gs[r, 4 + c])
            note = None if c < 2 else f"MAE {mae(v[c], v[1], reg3):.2f}"
            show(ax, v[c, :, :, z], lim, reg if c == 1 else None, flip=flip, note=note)
            if r == 0:
                ax.set_title(names[c], fontsize=7.5)
            if c == 0:
                ax.set_ylabel(row["label"], fontsize=7)

    fig.text(
        0.215,
        0.955,
        "A  Cross-sectional: held-out real lesion repainted",
        ha="center",
        fontsize=8,
        fontweight="bold",
    )
    fig.text(
        0.715,
        0.955,
        "B  Longitudinal: real change rendered on the real baseline",
        ha="center",
        fontsize=8,
        fontweight="bold",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300)
    print("wrote", args.out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
