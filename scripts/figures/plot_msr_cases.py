"""CarveMix, CarveMix with harmonised intensities and synthSEL on the same CarveMix lesion mask.

For each CarveMix case (an ISBI 2015 target and a donor session, scripts/msrepaint/msr_make_arms.py) four
rows: the original target, the official CarveMix (donor voxels pasted as delivered), CarveMix with
each image z-scored inside its brain before the paste (and mapped back to the target's scale to
be shown), and synthSEL painting the same carved region with the same label (arm synth_carve).
Columns: FLAIR, T1, the lesion mask (the CarveMix label, over the FLAIR) and a FLAIR zoom on the
inserted lesion, before and after. The slice is the one with most inserted lesion voxels in
tissue and the zoom is centred on the largest inserted lesion. One window per contrast, from the
target, for every row.

    uv run --extra viz python -I scripts/figures/plot_msr_cases.py --root data/interim/msr \
        --cases CM_01_000 CM_05_013 --out figures/msr_cases
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.ndimage import label


def load(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = folder.name
    f = np.asanyarray(nib.load(folder / f"{n}_flair.nii.gz").dataobj).astype(np.float32)
    t = np.asanyarray(nib.load(folder / f"{n}_t1.nii.gz").dataobj).astype(np.float32)
    s = np.asanyarray(nib.load(folder / f"{n}_seg.nii.gz").dataobj) > 0
    return f, t, s


def stats(v: np.ndarray) -> tuple[float, float]:
    m = v > 0
    return float(v[m].mean()), float(v[m].std())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("data/interim/msr"))
    ap.add_argument("--cases", nargs="+", default=["CM_01_000", "CM_05_013"])
    ap.add_argument("--out", type=Path, default=Path("figures/msr_cases"))
    args = ap.parse_args()
    plan = {p[0]: p for p in json.loads((args.root / "arms" / "carvemix_plan.json").read_text())}
    red = ListedColormap(["none", "#e41a1c"])
    blocks = []
    for c in args.cases:
        target, donor = plan[c][1], plan[c][2]
        f0, t0, s0 = load(args.root / "mni" / "isbi" / target)
        df, dt, _ = load(args.root / "mni" / "isbi" / donor)
        cm_f, cm_t, cm_s = load(args.root / "arms" / "carvemix1000" / c)
        sy_f, sy_t, _ = load(args.root / "arms" / "synth_carve" / ("SC" + c[2:]))
        packed = np.load(args.root / "arms" / "carvemix_regions" / f"{c}.npz")["region"]
        reg = np.unpackbits(packed)[: f0.size].reshape(f0.shape).astype(bool)
        brain = f0 > 0
        (mf, sf), (mt, st) = stats(f0), stats(t0)
        (dmf, dsf), (dmt, dst) = stats(df), stats(dt)
        # harmonised paste: donor z-scored with its own stats, shown on the target's scale
        h_f = np.where(reg, (df - dmf) / dsf * sf + mf, f0)
        h_t = np.where(reg, (dt - dmt) / dst * st + mt, t0)
        h_f, h_t = np.where(brain | reg, h_f, 0), np.where(brain | reg, h_t, 0)
        tissue = brain & (f0 > np.percentile(f0[brain], 25))
        ins = cm_s & reg & tissue
        z = int(np.argmax(ins.sum((0, 1))))
        lab, n = label(ins[:, :, z])
        big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
        xs, ys = np.nonzero(lab == big)
        cx, cy = int(xs.mean()), int(ys.mean())
        w = (slice(max(cx - 20, 0), cx + 20), slice(max(cy - 20, 0), cy + 20))
        title = f"{c.replace('_', ' ')}: {target.replace('_', ' ')}, donor {donor.replace('_', ' ')}"
        blocks.append({"title": title, "z": z, "w": w, "vf": np.percentile(f0[brain], 99.5),
                       "vt": np.percentile(t0[brain], 99.5), "f0": f0,
                       "rows": [("Original target", f0, t0, s0),
                                ("CarveMix, official", cm_f, cm_t, cm_s),
                                ("CarveMix, z-scored first", h_f, h_t, cm_s),
                                ("synthSEL", sy_f, sy_t, cm_s)]})
    heights = []
    for _ in blocks:
        heights += [0.28, 1, 1, 1, 1]
    nr = len(heights)
    fig = plt.figure(figsize=(6.6, 1.28 * 4 * len(blocks) + 0.3 * len(blocks)))
    gs = fig.add_gridspec(nr, 5, height_ratios=heights, wspace=0.03, hspace=0.06,
                          left=0.07, right=0.995, top=0.995, bottom=0.005)
    heads = ["FLAIR", "T1", "Lesion mask", "Zoom: target", "Zoom: result"]
    r = 0
    for bi, b in enumerate(blocks):
        z, w = b["z"], b["w"]
        sp = fig.add_subplot(gs[r, :])
        sp.axis("off")
        sp.text(0.0, 0.1, b["title"], fontsize=7.5, fontweight="bold", va="bottom", ha="left",
                transform=sp.transAxes)
        if bi == 0:
            for j_, t in enumerate(heads):
                sp.text((j_ + 0.5) / 5, 0.95, t, fontsize=7.5, ha="center", va="bottom",
                        transform=sp.transAxes)
        r += 1
        for name, f, t, s in b["rows"]:
            a = [fig.add_subplot(gs[r, j_]) for j_ in range(5)]
            a[0].imshow(np.rot90(f[:, :, z]), cmap="gray", vmin=0, vmax=b["vf"])
            a[1].imshow(np.rot90(t[:, :, z]), cmap="gray", vmin=0, vmax=b["vt"])
            a[2].imshow(np.rot90(f[:, :, z]), cmap="gray", vmin=0, vmax=b["vf"])
            a[2].imshow(np.rot90(s[:, :, z]), cmap=red, alpha=0.85, interpolation="nearest")
            for j_, img in ((3, b["f0"]), (4, f)):
                a[j_].imshow(np.rot90(img[:, :, z][w]), cmap="gray", vmin=0, vmax=b["vf"])
                a[j_].contour(np.rot90(s[:, :, z][w]).astype(float), levels=[0.5],
                              colors="#e41a1c", linewidths=0.7)
            a[0].set_ylabel(name, fontsize=6.3)
            for ax in a:
                ax.set_xticks([])
                ax.set_yticks([])
                for sp_ in ax.spines.values():
                    sp_.set_linewidth(0.3)
            r += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=170, bbox_inches="tight")
    print("wrote", args.out, [b["z"] for b in blocks])


if __name__ == "__main__":
    main()
