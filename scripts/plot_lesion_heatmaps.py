"""Where lesions fall: real against synthetic training labels in MNI space, as Basaran et al. Fig. 5.

Lesion frequency (share of scans with lesion at each voxel) of the label maps of: real MS sets
(ImaginEM training follow-ups, MSLesSeg training, ISBI 2015), and the synthetic sets of the
MSRepaint-style comparison: CarveMix on ISBI (the same labels are painted by synthSEL in arm
synth_carve) and the lesion-dictionary composites placed in healthy LEMON brains (arm synth_dict,
regenerated here with the seeds of scripts/msr_make_arms.py, masks only). All sets are in FSL
MNI152 1 mm space (scripts/msr_mni.py). Each panel title gives the Pearson correlation of its 3D
map with an independent real reference, inside the MNI brain: Open MS cross-sectional and MSLesSeg
test (52 scans), which no synthetic set is built from (the dictionaries reuse the ImaginEM and
MSLesSeg training masks, so those cannot serve as reference).

    uv run --extra viz python -I scripts/plot_lesion_heatmaps.py --root data/interim/msr \
        --out TFM_marcgarretabasora_M3/figures/lesion_heatmaps
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from msr_make_arms import composite_mask  # noqa: E402

from synthsel.data.imaginem import zscore  # noqa: E402


def seg(folder: Path) -> np.ndarray:
    return np.asanyarray(nib.load(folder / f"{folder.name}_seg.nii.gz").dataobj) > 0


def frequency(folders: list[Path]) -> np.ndarray:
    acc = None
    for f in folders:
        s = seg(f).astype(np.float32)
        acc = s if acc is None else acc + s
    return acc / len(folders)


def dictionary_masks(root: Path, per_space: int, spaces: int = 5, seed: int = 0) -> np.ndarray:
    """Same plan and seeds as make_synth_dict, first `per_space` cases of each LEMON space."""
    lemon = root / "mni" / "lemon"
    bases = json.loads((lemon / "scans.json").read_text())[:spaces]
    dictionary = []
    for s in ("imaginem_train", "mslesseg_train"):
        d = root / "mni" / s
        dictionary += [d / n for n in json.loads((d / "scans.json").read_text())]
    acc, n = None, 0
    for j, b in enumerate(bases):
        f = np.asanyarray(nib.load(lemon / b / f"{b}_flair.nii.gz").dataobj).astype(np.float32)
        brain = f > 0
        fz = zscore(f, brain)[0]
        for i in range(per_space):
            rng = np.random.default_rng(seed * 100_000 + j * 1000 + i)
            m = np.zeros(brain.shape, bool)
            for _ in range(5):
                m = composite_mask(dictionary, brain, fz, rng)
                if m.any():
                    break
            acc = m.astype(np.float32) if acc is None else acc + m
            n += 1
        print(f"dictionary: {b} done ({n} masks)", flush=True)
    return acc / n


def cache_path(out: Path) -> Path:
    """Intermediate arrays (derived from patient data) stay under data/, out of the thesis."""
    p = Path("data/interim/figure_cache") / f"{out.name}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("data/interim/msr"))
    ap.add_argument("--per-space", type=int, default=40, help="dictionary masks per LEMON brain")
    ap.add_argument("--out", type=Path, default=Path("TFM_marcgarretabasora_M3/figures/"
                                                     "lesion_heatmaps"))
    args = ap.parse_args()
    cache = cache_path(args.out)
    mni = args.root / "mni"

    def sets(name: str) -> list[Path]:
        return [mni / name / n for n in json.loads((mni / name / "scans.json").read_text())]

    if cache.exists():
        maps = dict(np.load(cache))
    else:
        cm = sorted((args.root / "arms" / "carvemix").iterdir())
        maps = {"imaginem": frequency(sets("imaginem_train")),
                "mslesseg": frequency(sets("mslesseg_train")),
                "isbi": frequency(sets("isbi")),
                "carvemix": frequency([c for c in cm if c.is_dir()]),
                "dictionary": dictionary_masks(args.root, args.per_space)}
        np.savez_compressed(cache, **maps)
    n = {"imaginem": len(sets("imaginem_train")), "mslesseg": len(sets("mslesseg_train")),
         "isbi": len(sets("isbi")),
         "carvemix": sum(1 for c in (args.root / "arms" / "carvemix").iterdir() if c.is_dir()),
         "dictionary": 5 * args.per_space}
    held = sets("openms") + sets("mslesseg_test")
    ref = frequency(held)  # independent real reference
    bg_img = nib.load(mni / "isbi" / "ISBI_01_01" / "ISBI_01_01_t1.nii.gz")
    bg = np.mean([np.asanyarray(nib.load(p / f"{p.name}_t1.nii.gz").dataobj)
                  for p in sets("isbi")[:5]], axis=0)
    inside = bg > np.percentile(bg[bg > 0], 5)

    def corr(m: np.ndarray) -> float:
        return float(np.corrcoef(m[inside], ref[inside])[0, 1])

    cols = [("imaginem", "ImaginEM training\n(real, n={})"), ("mslesseg",
            "MSLesSeg training\n(real, n={})"), ("isbi", "ISBI 2015\n(real, n={})"),
            ("carvemix", "CarveMix on ISBI\n(synthetic, n={})"),
            ("dictionary", "Lesion dictionaries\nin LEMON (synthetic, n={})")]
    zs = [70, 88, 104]  # MNI axial levels (voxel index in the padded 192 x 224 x 192 grid)
    fig, axes = plt.subplots(len(zs), len(cols), figsize=(2.1 * len(cols), 2.3 * len(zs)))
    for j, (k, title) in enumerate(cols):
        m = maps[k]
        vmax = np.percentile(m[m > 0], 99.5) if (m > 0).any() else 1.0
        for i, z in enumerate(zs):
            ax = axes[i, j]
            ax.imshow(np.rot90(bg[:, :, z]), cmap="gray")
            show = np.ma.masked_less(np.rot90(m[:, :, z]), vmax * 0.02)
            ax.imshow(show, cmap="hot", vmin=0, vmax=vmax, alpha=0.9)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"z = {z}", fontsize=8)
        r = f"\nr = {corr(m):.2f}"
        axes[0, j].set_title(title.format(n[k]) + r, fontsize=7.5)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print({k: round(corr(maps[k]), 3) for k in maps})
    print(f"wrote {args.out}.pdf/.png")
    del bg_img


if __name__ == "__main__":
    main()
