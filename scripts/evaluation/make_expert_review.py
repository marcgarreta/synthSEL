"""Blinded expert review of new lesions: real (ImaginEM label 2) vs synthetic (three renderers).

Builds a booklet of FLAIR patches (axial and coronal, centred on one lesion, no contour), in random
order, a rating sheet for the rater and a separate answer key. Each patch is windowed on its own
brain tissue, so global intensity differences between real and synthetic scans give no clue.

    uv run --extra viz python -I scripts/evaluation/make_expert_review.py \
        --sim data/synthetic/followup_merged --out data/expert_review --per-source 15
    # after the rater fills rating_sheet.csv (one copy per rater):
    uv run python -I scripts/evaluation/make_expert_review.py --analyse data/expert_review \
        --ratings rater1.csv [rater2.csv ...]

Patient images stay in --out (under data/, never committed).
"""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

SOURCES = ("real", "heuristic", "published", "diffusion")


def load_ras(path: Path) -> np.ndarray:
    return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj).astype(np.float32)


def components(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import generate_binary_structure, label

    return label(mask, structure=generate_binary_structure(3, 3))[0]


def candidates(sim: Path, raw: Path, lo: float, hi: float) -> dict[str, list[tuple]]:
    """(pair, image path, lesion mask) of new lesions with volume in [lo, hi] mm^3, per source."""
    out: dict[str, list[tuple]] = {s: [] for s in SOURCES}
    for folder in sorted(p for p in sim.iterdir() if (p / "changes.json").exists()):
        rec = json.loads((folder / "changes.json").read_text())
        pair = rec["pair"]
        voxel = float(np.prod(rec["spacing"]))
        labels = load_ras(folder / "t1_labels.nii.gz").astype(np.int32)
        for c in rec["changes"]:
            if c["step"] == 1 and c["kind"] == "new" and lo <= c["volume_after_mm3"] <= hi:
                for r in ("heuristic", "published", "diffusion"):
                    img = folder / f"t1_{r}_flair.nii.gz"
                    if img.exists():
                        out[r].append((pair, img, labels == c["lesion"]))
        seg_path = raw / pair / f"{pair}_seg.nii.gz"
        img = raw / pair / f"{pair}_flair_followup.nii.gz"
        if seg_path.exists() and img.exists():
            comp = components(load_ras(seg_path) == 2)
            for lid in range(1, comp.max() + 1):
                m = comp == lid
                if lo <= m.sum() * voxel <= hi:
                    out["real"].append((pair, img, m))
    return out


def patch(image: np.ndarray, mask: np.ndarray, half: int) -> tuple[np.ndarray, np.ndarray]:
    """Axial and coronal crops through the lesion's centre, windowed on the crop's brain voxels."""
    cx, cy, cz = np.argwhere(mask).mean(0).round().astype(int)
    pad = np.pad(image, half)
    cx, cy, cz = cx + half, cy + half, cz + half
    ax = pad[cx - half:cx + half, cy - half:cy + half, cz].T[::-1]
    co = pad[cx - half:cx + half, cy, cz - half:cz + half].T[::-1]
    tissue = np.concatenate([ax[ax > 0], co[co > 0]])
    lo_, hi_ = np.percentile(tissue, [1, 99.5]) if tissue.size else (0, 1)
    return [np.clip((p - lo_) / (hi_ - lo_ + 1e-6), 0, 1) for p in (ax, co)]


def build(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    rng = np.random.default_rng(args.seed)
    cands = candidates(args.sim, args.raw, args.min_mm3, args.max_mm3)
    items = []
    for s in SOURCES:
        pool = cands[s]
        print(f"{s}: {len(pool)} candidate lesions")
        for i in rng.permutation(len(pool))[: args.per_source]:
            items.append((s, *pool[i]))
    order = rng.permutation(len(items))
    args.out.mkdir(parents=True, exist_ok=True)
    key, cache = [], {}
    with PdfPages(args.out / "booklet.pdf") as pdf:
        per_page = 6
        for start in range(0, len(order), per_page):
            fig, axes = plt.subplots(per_page, 2, figsize=(5.5, 11))
            for row, j in enumerate(order[start:start + per_page]):
                src, pair, img_path, mask = items[j]
                if img_path not in cache:
                    cache.clear()
                    cache[img_path] = load_ras(img_path)
                ax_, co_ = patch(cache[img_path], mask, args.half)
                pid = f"P{start + row + 1:02d}"
                key.append({"id": pid, "source": src, "pair": pair, "voxels": int(mask.sum())})
                for k, (p, view) in enumerate(((ax_, "axial"), (co_, "coronal"))):
                    a = axes[row, k]
                    a.imshow(p, cmap="gray", vmin=0, vmax=1, interpolation="bicubic")
                    a.set_xticks([])
                    a.set_yticks([])
                    a.set_title(f"{pid} {view}" if k == 0 else view, fontsize=8)
            for row in range(len(order[start:start + per_page]), per_page):
                for k in range(2):
                    axes[row, k].axis("off")
            fig.suptitle("Each case: one lesion at the centre of the patch (FLAIR)", fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig, dpi=200)
            plt.close(fig)
    with open(args.out / "rating_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "real_or_synthetic (R/S)", "realism (1-5)", "comments"])
        for k in key:
            w.writerow([k["id"], "", "", ""])
    with open(args.out / "key_DO_NOT_SEND.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    (args.out / "INSTRUCTIONS.txt").write_text(
        "Blinded review of MS new lesions on FLAIR.\n\n"
        f"The booklet has {len(key)} cases. Each shows one lesion at the centre of the patch, in an\n"
        "axial and a coronal view. Some lesions are real and some are synthetic; the proportion\n"
        "is not given. For each case, fill one row of rating_sheet.csv:\n"
        "  real_or_synthetic: R if you think the lesion is real, S if synthetic\n"
        "  realism: 1 = clearly artificial, 3 = unsure, 5 = indistinguishable from a real lesion\n"
        "  comments: optional (what gave it away)\n\n"
        "Please rate each case independently and do not go back to change earlier answers.\n")
    print(f"wrote {len(key)} cases to {args.out}")


def analyse(args: argparse.Namespace) -> None:
    key = {r["id"]: r for r in csv.DictReader(open(args.analyse / "key_DO_NOT_SEND.csv"))}
    calls = []
    for path in args.ratings:
        rows = list(csv.reader(open(path)))[1:]
        rater = {r[0]: (r[1].strip().upper()[:1], float(r[2]) if r[2].strip() else np.nan)
                 for r in rows if r and r[0] in key}
        calls.append(rater)
        print(f"== {path}")
        for s in SOURCES:
            ids = [i for i in key if key[i]["source"] == s and i in rater]
            real = np.mean([rater[i][0] == "R" for i in ids])
            score = np.nanmean([rater[i][1] for i in ids])
            print(f"  {s:10s} n={len(ids):3d}  judged real {real:5.1%}  realism {score:.2f}")
        ids = list(rater)
        acc = np.mean([(rater[i][0] == "R") == (key[i]["source"] == "real") for i in ids])
        print(f"  accuracy of real/synthetic calls: {acc:.1%} (50 % = cannot tell)")
    if len(calls) >= 2:
        a, b = calls[0], calls[1]
        ids = [i for i in a if i in b]
        x = np.array([a[i][0] == "R" for i in ids])
        y = np.array([b[i][0] == "R" for i in ids])
        po = np.mean(x == y)
        pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        print(f"inter-rater kappa (raters 1-2): {(po - pe) / (1 - pe):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sim", type=Path, default=Path("data/synthetic/followup_merged"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw/imaginem_longitudinal"))
    ap.add_argument("--out", type=Path, default=Path("data/expert_review"))
    ap.add_argument("--per-source", type=int, default=15)
    ap.add_argument("--min-mm3", type=float, default=30.0)
    ap.add_argument("--max-mm3", type=float, default=400.0)
    ap.add_argument("--half", type=int, default=16, help="half width of the patch, voxels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--analyse", type=Path, help="review folder with key_DO_NOT_SEND.csv")
    ap.add_argument("--ratings", type=Path, nargs="*", default=[])
    args = ap.parse_args()
    analyse(args) if args.analyse else build(args)


if __name__ == "__main__":
    main()
