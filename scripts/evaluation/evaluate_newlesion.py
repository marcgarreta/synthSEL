"""Evaluate a trained new-lesion model on real cases (ImaginEM test, MSSEG-2).

    uv run --extra dl python -I scripts/evaluation/evaluate_newlesion.py \
        --checkpoint runs/newlesion/real/last.pt --cases data/newlesion/real_test \
        --out results/newlesion/real/imaginem_test

Whole-volume sliding-window prediction, threshold, removal of tiny components, then voxel Dice
and lesion-wise detection per case (`segmentation.newlesion.lesion_metrics`).
Writes <out>/per_case.csv and <out>/summary.json (per-case mean/median and pooled detection).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from synthsel.segmentation.newlesion import (
    build_unet,
    lesion_metrics,
    list_cases,
    load_case,
    postprocess,
    predict,
    summarise,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-pred", type=int, default=0, help="save binary predictions of N cases")
    ap.add_argument("--min-overlap", type=float, default=None,
                    help="fraction of a lesion that must overlap to count as detected "
                         "(default: config eval.min_overlap, else 0 = any touching voxel)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    e = cfg["eval"]
    model = build_unet(tuple(cfg["model"]["features"]), cfg["model"].get("in_channels", 2))
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()

    min_overlap = args.min_overlap if args.min_overlap is not None else e.get("min_overlap", 0.0)
    cases = list_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, folder in enumerate(cases):
        t0 = time.time()
        case = load_case(folder, mmap=False)
        prob = predict(model, case.image, cfg["data"]["patch"], e["overlap"], device,
                       bf16=cfg["train"]["bf16"])
        pred = postprocess(prob, e["threshold"], e["min_voxels"])
        r = {"case": case.name, **lesion_metrics(pred, case.label > 0, case.spacing, min_overlap)}
        rows.append(r)
        if i < args.save_pred:
            np.savez_compressed(args.out / f"{case.name}_pred.npz", pred=pred.astype(np.uint8))
        print(f"{case.name}: dice {r['dice']:.3f} sens {r['lesion_sensitivity']:.2f} "
              f"fp {int(r['fp'])} ({time.time() - t0:.0f}s)", flush=True)

    with open(args.out / "per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"checkpoint": str(args.checkpoint), "step": ck["step"], "cases_dir": str(args.cases),
               "arm": cfg.get("arm"), "min_overlap": min_overlap, **summarise(rows)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
