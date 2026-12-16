"""Figure of simulated follow-ups: one growing lesion and one new lesion, t0 -> tN, per renderer.

Rows: renderers (heuristic, published, diffusion, whichever were simulated); columns: time
points. Each panel is an axial FLAIR crop centred on the lesion, with the lesion contour of
that time point (yellow) and the baseline contour (cyan, dashed) for reference.

    uv run --extra viz python -I scripts/figures/plot_followup.py --pair MSVIS_039_01 \
        --sim data/synthetic/followup --out figures/followup_MSVIS_039_01
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from synthsel.plotting import axial


def load_ras(path: Path) -> np.ndarray:
    return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj).astype(np.float32)


def pick(changes: list[dict], kind: str) -> dict | None:
    """The change of `kind` at step 1 with the largest absolute volume change (growth limited
    to lesions under 600 mm3 so the crop shows the whole lesion)."""
    cands = [c for c in changes if c["step"] == 1 and c["kind"] == kind
             and (kind != "grow" or c["volume_before_mm3"] < 600)]
    if not cands:
        return None
    return max(cands, key=lambda c: abs(c["volume_after_mm3"] - c["volume_before_mm3"]))


def panel_rows(folder: Path, rec: dict, lesion: int, half: int, title: str, fig, gs_row,
               renderers: list[str]) -> None:
    steps = rec["steps"]
    labels = [load_ras(folder / f"t{k}_labels.nii.gz").astype(np.int32)
              for k in range(steps + 1)]
    last = labels[-1] == lesion
    idx = np.argwhere(last)
    cx, cy, cz = idx.mean(0).round().astype(int)
    z = int(np.argmax((last).sum((0, 1))))  # slice with the largest lesion area
    sl = (slice(max(cx - half, 0), cx + half), slice(max(cy - half, 0), cy + half))
    base0 = labels[0] == lesion
    imgs = {r: [load_ras(folder / ("t0_flair.nii.gz" if k == 0
                                   else f"t{k}_{r}_flair.nii.gz"))
                for k in range(steps + 1)] for r in renderers}
    vmax = np.percentile(imgs[renderers[0]][0][sl][..., z], 99.5)
    for i, r in enumerate(renderers):
        for k in range(steps + 1):
            ax = fig.add_subplot(gs_row[i, k])
            ax.imshow(axial(imgs[r][k][sl], z), cmap="gray", vmin=0, vmax=vmax)
            m = (labels[k] == lesion)[sl]
            if m[..., z].any():
                ax.contour(axial(m.astype(float), z), [0.5], colors="yellow", linewidths=0.8)
            if k > 0 and base0[sl][..., z].any():
                ax.contour(axial(base0[sl].astype(float), z), [0.5], colors="cyan",
                           linewidths=0.6, linestyles="--")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"t{k}" + (" (real)" if k == 0 else ""), fontsize=9)
            if k == 0:
                ax.set_ylabel(r, fontsize=9)
    fig.text(0.01, gs_row[0, 0].get_position(fig).y1 + 0.032, title, fontsize=10,
             fontweight="bold")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--sim", type=Path, default=Path("data/synthetic/followup"))
    ap.add_argument("--half", type=int, default=20, help="half width of the crop, voxels")
    ap.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = ap.parse_args()

    folder = args.sim / args.pair
    rec = json.loads((folder / "changes.json").read_text())
    renderers = rec["renderers"]
    grow, new = pick(rec["changes"], "grow"), pick(rec["changes"], "new")
    blocks = [(c, t) for c, t in ((grow, "Growing lesion (SEL-like)"), (new, "New lesion"))
              if c is not None]
    n_rows = len(blocks) * len(renderers)
    fig = plt.figure(figsize=(2.0 * (rec["steps"] + 1), 2.1 * n_rows + 0.6 * len(blocks)))
    outer = fig.add_gridspec(len(blocks), 1, hspace=0.4)
    for b, (c, title) in enumerate(blocks):
        gs = outer[b].subgridspec(len(renderers), rec["steps"] + 1, wspace=0.03, hspace=0.03)
        detail = (f"{title}: lesion {c['lesion']}, {c['volume_before_mm3']:.0f} -> "
                  f"{c['volume_after_mm3']:.0f} mm3 at t1"
                  + (f", {c['distance_mm']:.1f} mm/step" if c["kind"] == "grow" else "")
                  + (f", donor {c['donor']}" if c.get("donor") else ""))
        panel_rows(folder, rec, c["lesion"], args.half, detail, fig, gs, renderers)
    fig.suptitle(f"{args.pair}: synthetic follow-ups (FLAIR); yellow = lesion at tk, "
                 f"cyan dashed = baseline", fontsize=10)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}.png/.pdf")


if __name__ == "__main__":
    main()
