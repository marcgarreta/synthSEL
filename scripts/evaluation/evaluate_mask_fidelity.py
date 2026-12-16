"""Do the inserted lesions look like lesions to a segmenter trained on real scans?

A fidelity check of cross-sectional lesion synthesis in the way of Salem et al. (2019) and
Zhang J. et al. (2024): a lesion segmenter that never saw synthetic data is run on the synthetic
scans and its output is compared with the lesion mask that was inserted. The segmenter is the
`real` model of the cross-sectional test (3D U-Net trained on the real ImaginEM training scans, one
FLAIR as input). The scans are the synthetic variants of the 25 % subset built with each renderer
(rule-based `heuristic`, `carvemix`, `diffusion`: four variants of every pair). The inserted
lesions are the label of the matching new-lesion case; the real baseline lesions are the rest of
the cross-sectional label. For comparison, the same segmenter is run on the real follow-up of the
same pairs.

Per case: voxel recall of the inserted lesions (their voxels inside the prediction), their
lesion-wise detection rate (a lesion is detected when a fraction `--min-overlap` of it lies in the
prediction), and the detection rate of the real lesions of the same scan.

    uv run --extra dl python -I scripts/evaluation/evaluate_mask_fidelity.py \
        --xs $LUSTRE/crosssec --nl $LUSTRE/newlesion --models $RUNS/crosssec \
        --out results/mask_fidelity
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

from synthsel.segmentation.newlesion import build_unet, load_case, postprocess, predict
from synthsel.synthesis.copy_paste import STRUCT_26


def detection(pred: np.ndarray, mask: np.ndarray, min_overlap: float) -> tuple[int, int]:
    """(detected, total) lesions of `mask`, a lesion being detected when >= `min_overlap` of its
    voxels are in `pred`."""
    lab, n = label(mask, structure=STRUCT_26)
    hit = 0
    for i in range(1, n + 1):
        comp = lab == i
        hit += int((pred & comp).sum() >= max(1, min_overlap * comp.sum()))
    return hit, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xs", type=Path, required=True)
    ap.add_argument("--nl", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0, help="segmenter seed (xs_real_s<seed>)")
    ap.add_argument("--renderers", nargs="+", default=["heuristic", "carvemix", "diffusion"])
    ap.add_argument("--min-overlap", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.models / f"xs_real_s{args.seed}" / "last.pt", map_location="cpu",
                    weights_only=False)
    cfg = ck["config"]
    e = cfg["eval"]
    model = build_unet(tuple(cfg["model"]["features"]), cfg["model"].get("in_channels", 2))
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()

    def run(image: np.ndarray) -> np.ndarray:
        prob = predict(model, image, cfg["data"]["patch"], e["overlap"], device,
                       bf16=cfg["train"]["bf16"])
        return postprocess(prob, e["threshold"], e["min_voxels"]) > 0

    pairs = (args.xs / "real25.txt").read_text().split()
    rows = []
    # reference: the real follow-up of the same pairs
    for p in pairs[:args.limit or None]:
        case = load_case(args.xs / "real" / p, mmap=False)
        pred = run(case.image)
        gt = case.label > 0
        hit, n = detection(pred, gt, args.min_overlap)
        rows.append({"source": "real", "case": p, "n_inserted": 0, "inserted_recall": np.nan,
                     "inserted_tpr": np.nan, "real_tpr": hit / n if n else np.nan,
                     "dice": float(2 * (pred & gt).sum() / max(1, pred.sum() + gt.sum()))})
        print("real", p, flush=True)

    for ren in args.renderers:
        # new-lesion cases of this renderer, by (pair, seed)
        nl = {}
        for d in sorted(args.nl.glob(f"synth_{ren}*")):
            for f in d.iterdir():
                if (f / "meta.json").exists():
                    m = json.loads((f / "meta.json").read_text())
                    nl[(f.name, int(m.get("seed", 0)))] = f
        cases = sorted((args.xs / f"synth_{ren}").iterdir())[:args.limit or None]
        for folder in cases:
            case = load_case(folder, mmap=False)
            key = (case.meta["pair"], int(case.meta["variant"]))
            if key not in nl:
                continue
            inserted = np.load(nl[key] / "label.npy") > 0
            gt = case.label > 0
            real = gt & ~inserted
            pred = run(case.image)
            hit_i, n_i = detection(pred, inserted, args.min_overlap)
            hit_r, n_r = detection(pred, real, args.min_overlap)
            rows.append({"source": ren, "case": case.name, "n_inserted": n_i,
                         "inserted_recall": float((pred & inserted).sum() / max(1, inserted.sum())),
                         "inserted_tpr": hit_i / n_i if n_i else np.nan,
                         "real_tpr": hit_r / n_r if n_r else np.nan,
                         "dice": float(2 * (pred & gt).sum() / max(1, pred.sum() + gt.sum()))})
            print(ren, case.name, flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "per_case.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    summary = {}
    for src in ["real", *args.renderers]:
        r = [x for x in rows if x["source"] == src]
        if r:
            summary[src] = {k: float(np.nanmean([x[k] for x in r]))
                            for k in ("inserted_recall", "inserted_tpr", "real_tpr", "dice")}
            summary[src]["cases"] = len(r)
    summary["segmenter"] = f"xs_real_s{args.seed}"
    summary["min_overlap"] = args.min_overlap
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
