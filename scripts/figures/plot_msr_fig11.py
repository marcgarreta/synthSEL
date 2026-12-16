"""CarveMix against synthSEL on the same CarveMix masks, laid out as MSRepaint Fig. 11 (Zhang J. et al., 2025).

(a) one ISBI 2015 target in MNI space (scripts/msrepaint/msr_mni.py); (b), (c) two CarveMix cases built on
that target (cases on different targets: one block per case, its target first) (scripts/msrepaint/msr_make_arms.py carvemix), each as pasted by CarveMix and as painted by
synthSEL with the same label (arm synth_carve). Whole-brain axial slices: T1, FLAIR and the lesion
mask on FLAIR. One axial slice for every row, with most inserted lesion voxels in tissue in both cases; the
yellow arrow points at the largest inserted lesion. Intensities are the raw MNI volumes, with the
target's window for every row (what the segmenter was trained on).

    uv run --extra viz python -I scripts/figures/plot_msr_fig11.py --root data/interim/msr \
        --cases CM_04_003 CM_05_023 --out TFM_marcgarretabasora_M3/figures/msr_carvemix_vs_synthsel
"""

from __future__ import annotations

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
    ap.add_argument("--cases", nargs=2, default=["CM_04_003", "CM_05_023"])
    ap.add_argument("--out", type=Path,
                    default=Path("TFM_marcgarretabasora_M3/figures/msr_carvemix_vs_synthsel"))
    args = ap.parse_args()
    plan = {p[0]: p for p in json.loads((args.root / "arms" / "carvemix_plan.json").read_text())}
    # cases on one target share its row and slice (as MSRepaint); otherwise each case gets its
    # own block: target, CarveMix, synthSEL
    groups: dict[str, list[str]] = {}
    for c in args.cases:
        groups.setdefault(plan[c][1], []).append(c)
    rows, letters = [], iter("abcdef")
    for target, cases in groups.items():
        f0, t0, s0 = load(args.root / "mni" / "isbi" / target)
        brain = f0 > 0
        tissue = brain & (f0 > np.percentile(f0[brain], 25))
        xs, ys = np.nonzero(brain.any(2))  # crop to the brain in the axial plane
        crop = (slice(max(xs.min() - 4, 0), xs.max() + 5),
                slice(max(ys.min() - 4, 0), ys.max() + 5))
        win = (np.percentile(f0[brain], 99.5), np.percentile(t0[brain], 99.5), crop)
        loaded = []
        for c in cases:
            cm = load(args.root / "arms" / "carvemix" / c)
            syn = load(args.root / "arms" / "synth_carve" / ("SC" + c[2:]))
            new = region(args.root, c, f0.shape) & cm[2] & ~s0 & tissue
            loaded.append((c, cm, syn, new))
        # one slice for the block: most inserted voxels in tissue in all its cases
        z = int(np.argmax(np.min([n.sum((0, 1)) for *_, n in loaded], axis=0)))
        rows.append((f"({next(letters)})", "Original\n" + target.replace("_", " "),
                     (f0, t0, s0), z, None, win))
        for k, (c, cm, syn, new) in enumerate(loaded):
            lab, _ = label(new[:, :, z])
            big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
            bx, by = np.nonzero(lab == big)
            xy = (bx.mean(), by.mean())
            tag = f"{c.replace('_', ' ')} (donor {plan[c][2].replace('_', ' ')})"
            letter = f"({next(letters)})" if len(groups) == 1 else None
            rows.append((letter, f"CarveMix\n{tag}", cm, z, xy, win))
            rows.append((None, "synthSEL\n(same CarveMix mask)", syn, z, xy, win))
        print(f"{target}: slice z={z}")

    red = ListedColormap(["none", "#e41a1c"])
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(6.6, 2.35 * n),
                             gridspec_kw=dict(hspace=0.06, wspace=0.04))
    for i, (letter, name, (f, t, s), z, xy, (vf, vt, crop)) in enumerate(rows):
        imgs = [(t, vt, None), (f, vf, None), (f, vf, s)]
        for j, (img, vmax, seg) in enumerate(imgs):
            a = axes[i, j]
            a.imshow(np.rot90(img[:, :, z][crop]), cmap="gray", vmin=0, vmax=vmax)
            if seg is not None:
                a.imshow(np.rot90(seg[:, :, z][crop]), cmap=red, alpha=0.6,
                         interpolation="nearest")
            if xy is not None and j < 2:
                # pixel coords after crop + rot90: col = x, row = (ny - 1) - y
                ny = crop[1].stop - crop[1].start
                px, py = xy[0] - crop[0].start, (ny - 1) - (xy[1] - crop[1].start)
                a.annotate("", xy=(px + 3, py + 3), xytext=(px + 22, py + 22),
                           arrowprops=dict(arrowstyle="-|>", color="#ffd92f", lw=1.6))
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        axes[i, 0].set_ylabel(name, fontsize=7.5)
        if letter:
            axes[i, 0].text(-0.32, 1.02, letter, transform=axes[i, 0].transAxes,
                            fontsize=10, fontweight="bold", va="bottom")
    for j, t in enumerate(["T1", "FLAIR", "Lesion mask"]):
        axes[0, j].set_title(t, fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
