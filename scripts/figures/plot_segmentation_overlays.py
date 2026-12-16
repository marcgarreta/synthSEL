"""Cross-sectional segmentation of one real test case per test set by each training arm.

The figure follows the qualitative comparison of CarveMix (Zhang X. et al., 2021, Fig. 2) and
MSRepaint (Zhang J. et al., 2025, Fig. 10): the FLAIR, the expert annotation and the prediction of
each arm (seed 0) as red contours on the same axial slice.

Case selection (fixed rule, not chosen by eye): in each test set, the case whose Dice with the
`xs_real25` model (seed 0) is closest to that model's median Dice on the set. Slice: the axial
slice with the most annotated lesion voxels.

The predictions are made locally with the CESGA checkpoints (`evaluate_newlesion.py --save-pred`);
their Dice reproduces the CESGA `per_case.csv`, and the Dice printed on each panel is the 3D Dice
of the whole case, not of the slice:

    F=data/interim/crosssec_fig
    for a in real real25 real25_heuristic real25_carvemix real25_diffusion; do
      uv run --extra dl python -I scripts/evaluation/evaluate_newlesion.py --checkpoint $F/ckpt/$a.pt \
          --cases $F/cases --out $F/pred/$a --save-pred 3; done
    uv run --extra viz python -I scripts/figures/plot_segmentation_overlays.py

Writes TFM_marcgarretabasora_M3/figures/crosssec_overlays.pdf.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "TFM_marcgarretabasora_M3" / "figures"
ARMS = [
    ("real", "real"),
    ("real25", "real25"),
    ("real25_heuristic", "+ heuristic"),
    ("real25_carvemix", "+ CarveMix"),
    ("real25_diffusion", "+ diffusion"),
]
# (case, row label, flip left-right so that every row shows the patient's right on the left)
CASES = [
    ("MSVIS_048_02", "ImaginEM", False),
    ("MSL_P67", "MSLesSeg", True),
    ("OMSX_patient25", "Open MS", True),
]
RED = "#e0262b"


def dice_of(pred_dir: Path, case: str) -> float:
    with open(pred_dir / "per_case.csv") as f:
        return next(float(r["dice"]) for r in csv.DictReader(f) if r["case"] == case)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=ROOT / "data/interim/crosssec_fig")
    args = ap.parse_args()

    mpl.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42})
    ncol = 2 + len(ARMS)
    fig, axes = plt.subplots(len(CASES), ncol, figsize=(17 / 2.54, 0.98 * 17 / 2.54 * 3 / ncol),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.05})
    for i, (case, label, flip) in enumerate(CASES):
        img = np.load(args.dir / "cases" / case / "image.npy").astype(np.float32)[0]
        gt = np.load(args.dir / "cases" / case / "label.npy") > 0
        z = int(gt.sum(axis=(0, 1)).argmax())
        brain = img[..., z] != 0
        xs, ys = np.where(brain)
        box = (slice(xs.min(), xs.max() + 1), slice(ys.min(), ys.max() + 1))
        lo, hi = np.percentile(img[..., z][brain], [1, 99.5])

        def show(ax, mask=None, note=None, _img=img, _z=z, _box=box, _lo=lo, _hi=hi, _flip=flip):
            def orient(a):
                a = a[_box]
                return np.rot90(a[::-1] if _flip else a)
            sl = _img[..., _z]
            ax.imshow(orient(np.where(sl == 0, _lo, sl)), cmap="gray", vmin=_lo, vmax=_hi,
                      interpolation="nearest")
            if mask is not None and mask[..., _z].any():
                ax.contour(orient(mask[..., _z]).astype(float), levels=[0.5], colors=RED,
                           linewidths=0.5)
            if note:
                ax.text(0.97, 0.03, note, transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=6, color="white",
                        bbox={"facecolor": "black", "alpha": 0.6, "pad": 1, "edgecolor": "none"})
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

        row = axes[i]
        show(row[0])
        show(row[1], gt)
        for j, (arm, _) in enumerate(ARMS):
            pred = np.load(args.dir / "pred" / arm / f"{case}_pred.npz")["pred"] > 0
            d = dice_of(args.dir / "pred" / arm, case)
            show(row[2 + j], pred, f"Dice {d:.2f}")
        row[0].set_ylabel(label, fontsize=7)
        if i == 0:
            for ax, t in zip(row, ["FLAIR", "Expert", *[a[1] for a in ARMS]], strict=True):
                ax.set_title(t, fontsize=7)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "crosssec_overlays.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.dir / "crosssec_overlays.png", dpi=200, bbox_inches="tight")
    print(f"wrote {OUT / 'crosssec_overlays.pdf'}")


if __name__ == "__main__":
    main()
