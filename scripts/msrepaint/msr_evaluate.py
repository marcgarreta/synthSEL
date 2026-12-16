"""MSRepaint-style synthesis comparison, step 4: test a trained LST-AI network on MNI test sets.

Runs in LST-AI's environment (it imports `lst_training.inference`), with this repository's
`src` on PYTHONPATH for the metrics. Inference is LST-AI's own network stage with the settings
of its training loader (`--intensity-range minus1-1 --mask-from flair`), threshold 0.5, no
minimum lesion size; inputs are the padded MNI volumes of scripts/msrepaint/msr_mni.py.

Metrics per case are MSRepaint's (Fig. 11), computed with synthsel.segmentation.newlesion.
lesion_metrics (26-connected lesions, any overlap counts, as in ISBI 2015 / MSSEG-2):
Dice (= voxel F1), voxel precision, voxel sensitivity, lesion TPR, lesion FPR (= 1 - lesion
precision) and lesion F1.

    PYTHONPATH=~/opt/LST-AI/training:src python scripts/msrepaint/msr_evaluate.py \
        --checkpoints <run>/UNet3D_MS_final_<name>.pt --tests $MNI/openms $MNI/mslesseg_test \
        --out results/msr/<arm>_s<seed>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from lst_training.inference import adapt_shape, load_checkpoint, preprocess, segment

from synthsel.segmentation.newlesion import lesion_metrics

GRID = (192, 224, 192)
KEYS = ("dice", "voxel_ppv", "voxel_tpr", "lesion_tpr", "lesion_fpr", "lesion_f1")


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    m = lesion_metrics(pred, gt)
    return {"dice": m["dice"], "voxel_ppv": m["voxel_ppv"], "voxel_tpr": m["voxel_tpr"],
            "lesion_tpr": m["lesion_sensitivity"],
            "lesion_fpr": 1 - m["lesion_precision"] if np.isfinite(m["lesion_precision"])
            else float("nan"),
            "lesion_f1": m["lesion_f1"], "n_gt": m["n_gt"], "n_pred": m["n_pred"],
            "gt_voxels": m["gt_voxels"], "pred_voxels": m["pred_voxels"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True,
                    help="one network, or several averaged (an ensemble)")
    ap.add_argument("--tests", type=Path, nargs="+", required=True, help="msr_mni.py set dirs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--save-pred", type=int, default=3, help="predictions saved per test set")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_checkpoint(c, device) for c in args.checkpoints]
    summary = {"checkpoints": [str(c) for c in args.checkpoints], "threshold": args.threshold}
    for test in args.tests:
        names = json.loads((test / "scans.json").read_text())
        rows = []
        out = args.out / test.name
        out.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(names):
            fimg = nib.load(test / n / f"{n}_flair.nii.gz")
            flair, pad = adapt_shape(fimg.get_fdata(), GRID)
            t1, _ = adapt_shape(nib.load(test / n / f"{n}_t1.nii.gz").get_fdata(), GRID)
            gt = np.asanyarray(nib.load(test / n / f"{n}_seg.nii.gz").dataobj) > 0
            image = preprocess(flair, t1, "minus1-1", "flair")
            prob = segment(models, image, device)
            pred = np.pad(prob > args.threshold, pad)
            rows.append({"case": n, **metrics(pred, gt)})
            if i < args.save_pred:
                nib.save(nib.Nifti1Image(pred.astype(np.uint8), fimg.affine),
                         out / f"{n}_pred.nii.gz")
            print(f"{test.name} {n} dice {rows[-1]['dice']:.3f} "
                  f"lesion F1 {rows[-1]['lesion_f1']:.3f}", flush=True)
        with open(out / "per_case.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        summary[test.name] = {k: {"mean": float(np.nanmean([r[k] for r in rows])),
                                  "median": float(np.nanmedian([r[k] for r in rows])),
                                  "n": int(np.isfinite([r[k] for r in rows]).sum())}
                              for k in KEYS}
        print(test.name, {k: round(v["mean"], 3) for k, v in summary[test.name].items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
