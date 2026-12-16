"""Gallery of CarveMix against synthSEL on every ISBI 2015 target, to choose the figure.

One CarveMix case per ISBI target session (21), each shown as: the target FLAIR with the carved
region, a zoom on the target, the zoom after the official CarveMix (donor intensities pasted as
delivered), after CarveMix with each image z-scored inside its brain first, and after synthSEL on
the same carved region and label (arm synth_carve). Zooms are centred on the largest inserted
lesion on the slice with most carved lesion voxels in tissue, and use one window per column
pair (official: the target's raw window; the others: z-units). Written in sheets of 7 cases.

    uv run --extra viz python -I scripts/figures/plot_msr_gallery.py --root data/interim/msr \
        --out figures/msr_gallery
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import label


def load(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = folder.name
    f = np.asanyarray(nib.load(folder / f"{n}_flair.nii.gz").dataobj).astype(np.float32)
    t = np.asanyarray(nib.load(folder / f"{n}_t1.nii.gz").dataobj).astype(np.float32)
    s = np.asanyarray(nib.load(folder / f"{n}_seg.nii.gz").dataobj) > 0
    return f, t, s


def zs(v: np.ndarray) -> np.ndarray:
    m = v > 0
    return np.where(m, (v - v[m].mean()) / v[m].std(), -4.0).astype(np.float32)


def region(root: Path, case: str, shape) -> np.ndarray:
    packed = np.load(root / "arms" / "carvemix_regions" / f"{case}.npz")["region"]
    return np.unpackbits(packed)[: int(np.prod(shape))].reshape(shape).astype(bool)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("data/interim/msr"))
    ap.add_argument("--out", type=Path, default=Path("figures/msr_gallery"))
    ap.add_argument("--per-sheet", type=int, default=7)
    args = ap.parse_args()
    picks = json.loads(Path(__file__).with_name("msr_gallery_cases.json").read_text())  # [target, case, donor]
    plan = {p[0]: p for p in json.loads((args.root / "arms" / "carvemix_plan.json").read_text())}
    rows = []
    for target, case, donor in picks:
        sc = "SC" + case[2:]
        if not (args.root / "arms" / "synth_carve" / sc).exists():
            continue
        f0, t0, s0 = load(args.root / "mni" / "isbi" / target)
        brain = f0 > 0
        cm_f, cm_t, cm_s = load(args.root / "arms" / "carvemix1000" / case)
        sy_f, sy_t, _ = load(args.root / "arms" / "synth_carve" / sc)
        df, dt, _ = load(args.root / "mni" / "isbi" / donor)
        reg = region(args.root, case, f0.shape)
        tissue = brain & (f0 > np.percentile(f0[brain], 25))
        score = (reg & cm_s & tissue).sum((0, 1))
        if score.max() == 0:
            continue
        z = int(np.argmax(score))
        lab, n = label(reg[:, :, z] & cm_s[:, :, z] & tissue[:, :, z])
        big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
        xs, ys = np.nonzero(lab == big)
        cx, cy = int(xs.mean()), int(ys.mean())
        w = (slice(max(cx - 22, 0), cx + 22), slice(max(cy - 22, 0), cy + 22))
        f0z, dfz = zs(f0), zs(df)
        harm = np.where(reg, dfz, f0z)
        syz = zs(sy_f)
        vf = np.percentile(f0[brain], 99.5)
        vz = np.percentile(f0z[brain], 99.5)
        rows.append({"name": f"{case} on {target}\n(donor {donor})", "z": z, "w": w,
                     "target": f0[:, :, z], "reg": reg[:, :, z], "vf": vf, "vz": vz,
                     "imgs": [(f0, "raw"), (cm_f, "raw"), (harm, "z"), (syz, "z")]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheets = [rows[i:i + args.per_sheet] for i in range(0, len(rows), args.per_sheet)]
    for k, sheet in enumerate(sheets, 1):
        fig, axes = plt.subplots(len(sheet), 5, figsize=(8.2, 1.55 * len(sheet) + 0.3))
        axes = np.atleast_2d(axes)
        for i, r in enumerate(sheet):
            z, w = r["z"], r["w"]
            axes[i, 0].imshow(np.rot90(r["target"]), cmap="gray", vmin=0, vmax=r["vf"])
            axes[i, 0].contour(np.rot90(r["reg"]), levels=[0.5], colors="#ffd92f", linewidths=0.5)
            for j, (img, kind) in enumerate(r["imgs"], 1):
                lo, hi = (0, r["vf"]) if kind == "raw" else (-2.5, r["vz"])
                crop = img[:, :, z][w]
                axes[i, j].imshow(np.rot90(crop), cmap="gray", vmin=lo, vmax=hi)
                axes[i, j].contour(np.rot90(r["reg"][w]), levels=[0.5], colors="#ffd92f",
                                   linewidths=0.6, linestyles="--")
            axes[i, 0].set_ylabel(r["name"], fontsize=6)
            for a in axes[i]:
                a.set_xticks([])
                a.set_yticks([])
        for j, t in enumerate(["target + carved region", "target (zoom)", "CarveMix, official",
                               "CarveMix, z-scored first", "synthSEL"]):
            axes[0, j].set_title(t, fontsize=7)
        fig.tight_layout(h_pad=0.3, w_pad=0.2)
        fig.savefig(f"{args.out}_{k}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
        print("wrote", f"{args.out}_{k}.png", [r["name"].split(" on ")[0] for r in sheet])


if __name__ == "__main__":
    main()
