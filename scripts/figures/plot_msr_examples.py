"""CarveMix against synthSEL on the same CarveMix masks, as MSRepaint Fig. 9 (Zhang J. et al., 2025).

Two CarveMix cases (scripts/msrepaint/msr_make_arms.py carvemix), each on its own ISBI 2015 target in MNI
space (scripts/msrepaint/msr_mni.py), shown as pasted by CarveMix and as painted by synthSEL in the same
carved region with the same label (arm synth_carve). Rows per case: the target, CarveMix and
synthSEL, on the slice with most inserted lesion voxels in tissue; columns: FLAIR, T1, lesion mask and a FLAIR zoom on the
carved region, before and after (dashed: carved region, the only voxels that differ from the
target). Intensities are the raw MNI volumes, one window per contrast for every row.

    uv run --extra viz python -I scripts/figures/plot_msr_examples.py --root data/interim/msr \
        --cases CM_03_000 CM_02_004 --out TFM_marcgarretabasora_M3/figures/msr_carvemix_vs_synthsel
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap


def load(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = folder.name
    f = np.asanyarray(nib.load(folder / f"{n}_flair.nii.gz").dataobj).astype(np.float32)
    t = np.asanyarray(nib.load(folder / f"{n}_t1.nii.gz").dataobj).astype(np.float32)
    s = np.asanyarray(nib.load(folder / f"{n}_seg.nii.gz").dataobj) > 0
    return f, t, s


def region(root: Path, case: str, shape: tuple[int, ...]) -> np.ndarray:
    f = root / "arms" / f"{case}.npz"
    if not f.exists():
        f = root / "arms" / "carvemix_regions" / f"{case}.npz"
    packed = np.load(f)["region"]
    return np.unpackbits(packed)[: int(np.prod(shape))].reshape(shape).astype(bool)


def ax_slice(v: np.ndarray, z: int) -> np.ndarray:
    return np.rot90(v[:, :, z])  # MNI axial, anterior up


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("data/interim/msr"))
    ap.add_argument("--cases", nargs=2, default=["CM_03_000", "CM_02_004"])
    ap.add_argument("--harmonise", action="store_true",
                    help="z-score every image inside its brain before the CarveMix paste "
                         "(the official code does not), and show all rows in z-units")
    ap.add_argument("--out", type=Path,
                    default=Path("TFM_marcgarretabasora_M3/figures/msr_carvemix_vs_synthsel"))
    args = ap.parse_args()
    plan = {p[0]: p for p in json.loads((args.root / "arms" / "carvemix_plan.json").read_text())}
    harm = args.harmonise
    red = ListedColormap(["none", "#e41a1c"])

    def zs(v: np.ndarray) -> np.ndarray:
        m = v > 0
        z = (v - v[m].mean()) / v[m].std()
        return np.where(m, z, -4.0).astype(np.float32)

    # every case brings its own target: rows target / CarveMix / synthSEL, each block on its own
    # axial slice, the one with most newly inserted lesion voxels in tissue (not CSF)
    rows = []
    for c in args.cases:
        _, target, donor, _ = plan[c]
        f0, t0, s0 = load(args.root / "mni" / "isbi" / target)
        brain = f0 > 0
        cm = load(args.root / "arms" / "carvemix" / c)
        syn = load(args.root / "arms" / "synth_carve" / ("SC" + c[2:]))
        reg = region(args.root, c, f0.shape)
        tissue = brain & (f0 > np.percentile(f0[brain], 25))
        new = reg & cm[2] & ~s0 & tissue
        z = int(np.argmax(new.sum((0, 1))))
        vf, vt = np.percentile(f0[brain], 99.5), np.percentile(t0[brain], 99.5)
        if harm:
            df, dt, _ = load(args.root / "mni" / "isbi" / donor)
            df, dt = zs(df), zs(dt)
            cm = (np.where(reg, df, zs(f0)), np.where(reg, dt, zs(t0)), cm[2])
            syn = (zs(syn[0]), zs(syn[1]), syn[2])
            f0, t0, vf, vt = zs(f0), zs(t0), 4.0, 4.0
        lo = -2.5 if harm else 0.0
        from scipy.ndimage import label
        lab, n = label(new[:, :, z])
        big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
        xs, ys = np.nonzero(lab == big)
        cx, cy, half = int(xs.mean()), int(ys.mean()), 24
        w = (slice(max(cx - half, 0), cx + half), slice(max(cy - half, 0), cy + half))
        ctx = dict(z=z, vf=vf, vt=vt, lo=lo, f0=f0, reg=reg, w=w)
        tag = f"{c.replace('_', ' ')}\n(donor {donor.replace('_', ' ')})"
        rows.append((f"Target\n{target.replace('_', ' ')}", (f0, t0, s0), ctx, False))
        rows.append((f"CarveMix\n{tag}", cm, ctx, True))
        rows.append((f"synthSEL\n{tag}", syn, ctx, True))

    fig, axes = plt.subplots(len(rows), 5, figsize=(10, 2.05 * len(rows)))
    for i, (name, (f, t, s), k, zoom) in enumerate(rows):
        z, vf, vt, lo, w = k["z"], k["vf"], k["vt"], k["lo"], k["w"]
        axes[i, 0].imshow(ax_slice(f, z), cmap="gray", vmin=lo, vmax=vf)
        axes[i, 1].imshow(ax_slice(t, z), cmap="gray", vmin=lo, vmax=vt)
        axes[i, 2].imshow(ax_slice(f, z), cmap="gray", vmin=lo, vmax=vf)
        axes[i, 2].imshow(ax_slice(s, z), cmap=red, alpha=0.8, interpolation="nearest")
        if zoom:
            for j, img in ((3, k["f0"]), (4, f)):
                axes[i, j].imshow(np.rot90(img[:, :, z][w]), cmap="gray", vmin=lo, vmax=vf)
                axes[i, j].contour(np.rot90(k["reg"][:, :, z][w]), levels=[0.5],
                                   colors="#ffd92f", linewidths=0.8, linestyles="--")
        else:
            axes[i, 3].axis("off")
            axes[i, 4].axis("off")
        axes[i, 0].set_ylabel(name, fontsize=7.5)
        for a in axes[i]:
            a.set_xticks([])
            a.set_yticks([])
        print(f"{name.splitlines()[0]}: slice z={z}")
    for j, t in enumerate(["FLAIR", "T1", "Lesion mask", "Zoom: target", "Zoom: result"]):
        axes[0, j].set_title(t, fontsize=9)
    fig.tight_layout(h_pad=0.4, w_pad=0.2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
