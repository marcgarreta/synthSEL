"""Compare TimeLesSeg's longitudinal segmentations with the known change of the synthetic data.

Synthetic follow-ups (simulate_followup.py) know the change of every lesion exactly, so a
longitudinal segmenter can be scored on what real data cannot label:

- per-lesion volume change of growing, shrinking and stable lesions (measured = predicted volume
  at t_k minus at t_k-1, inside a 2-voxel neighbourhood of the lesion), against the inserted change:
  Bland-Altman agreement, detection of enlarging lesions (> 10 % per step), ROC AUC;
- false change on stable lesions, and drift over the three steps (t3 vs t0);
- detection of new lesions; Dice of the cross-sectional baseline segmentation.

On real ImaginEM pairs, only what is labelled is scored: Dice at baseline (label 1) and follow-up
(any label), detection of new lesions (label 2) and new predicted components that match no lesion.

    uv run python -I scripts/evaluate_timelesseg.py synthetic --sim $SIM/final120k_pv \
        --pred $LUSTRE/timelesseg/final120k_pv --out results/timelesseg_final120k_pv
    uv run python -I scripts/evaluate_timelesseg.py real --raw data/raw/imaginem_longitudinal \
        --pairs FIS_005_01,... --pred $LUSTRE/timelesseg/real --out results/timelesseg_real
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation

from synthsel.dynamics.evolution import components
from synthsel.evaluation import longitudinal as ev
from synthsel.synthesis.copy_paste import STRUCT_26


def load(path: Path) -> np.ndarray:
    return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj)


def pred(folder: Path) -> np.ndarray | None:
    hits = sorted(folder.glob("*_timelesseg_ensemble.nii.gz")) or sorted(
        folder.glob("*_timelesseg.nii.gz"))
    return load(hits[0]) > 0 if hits else None


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def auc(truth: np.ndarray, score: np.ndarray) -> float:
    truth = np.asarray(truth, bool)
    n1, n0 = truth.sum(), (~truth).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = np.asarray(score).argsort().argsort() + 1
    return float((ranks[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def synthetic(args: argparse.Namespace) -> None:
    rows, new_rows, base_dice = [], [], []
    for folder in sorted(p for p in args.sim.iterdir() if (p / "changes.json").exists()):
        rec = json.loads((folder / "changes.json").read_text())
        steps, voxel = rec["steps"], float(np.prod(rec["spacing"]))
        labels = [load(folder / f"t{k}_labels.nii.gz").astype(np.int32) for k in range(steps + 1)]
        p0 = pred(args.pred / folder.name / "t0")
        if p0 is None:
            continue
        if p0.shape != labels[0].shape:
            raise SystemExit(f"{folder.name}: prediction {p0.shape} vs labels {labels[0].shape}")
        base_dice.append(dice(p0, labels[0] > 0))
        for rend in rec["renderers"]:
            preds = [p0] + [pred(args.pred / folder.name / rend / f"t{k}")
                            for k in range(1, steps + 1)]
            if any(p is None for p in preds):
                continue
            for c in rec["changes"]:
                k, lid = c["step"], c["lesion"]
                now = labels[k] == lid
                if c["kind"] == "new":
                    new_rows.append({"pair": folder.name, "renderer": rend, "step": k,
                                     "lesion": lid, "volume_mm3": c["volume_after_mm3"],
                                     "detected": bool((preds[k] & now).any())})
                    continue
                mine = (labels[k - 1] == lid) | now
                others = ((labels[k - 1] > 0) | (labels[k] > 0)) & ~mine
                region = binary_dilation(mine, STRUCT_26, iterations=args.margin) & ~others
                v = [float((p & region).sum()) * voxel for p in preds]
                rows.append({"pair": folder.name, "renderer": rend, "step": k, "lesion": lid,
                             "kind": c["kind"], "volume_before_mm3": c["volume_before_mm3"],
                             "inserted_change_mm3": c["volume_after_mm3"] - c["volume_before_mm3"],
                             "measured_change_mm3": v[k] - v[k - 1],
                             "predicted_t0_mm3": v[0], "predicted_tk_mm3": v[k]})
        print(f"{folder.name}: done", flush=True)
    if not rows:
        raise SystemExit("no predictions found")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_lesion.csv", rows), ("new_lesions.csv", new_rows)):
        if data:
            with open(args.out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    summary = {"baseline_dice_median": float(np.median(base_dice)), "pairs": len(base_dice)}
    for rend in sorted({r["renderer"] for r in rows}):
        rr = [r for r in rows if r["renderer"] == rend]
        ins = np.array([r["inserted_change_mm3"] for r in rr])
        meas = np.array([r["measured_change_mm3"] for r in rr])
        vb = np.array([r["volume_before_mm3"] for r in rr])
        kind = np.array([r["kind"] for r in rr])
        stable = kind == "stable"
        s = {"n": len(rr),
             "agreement": ev.change_agreement(ins, meas),
             "detection": ev.detection_table(ins, meas, vb),
             "auc_enlarging": auc(ins > 0.1 * vb, meas / vb),
             "auc_grow_vs_stable": auc((kind == "grow")[(kind == "grow") | stable],
                                       (meas / vb)[(kind == "grow") | stable])}
        rel_stable = np.abs(meas[stable]) / vb[stable]
        s["stable_abs_rel_change_median"] = float(np.median(rel_stable)) if stable.any() else None
        s["stable_false_change_share"] = float(np.mean(rel_stable > 0.1)) if stable.any() else None
        last = [r for r in rr if r["kind"] == "stable" and r["step"] == max(x["step"] for x in rr)]
        drift = [(r["predicted_tk_mm3"] - r["predicted_t0_mm3"]) / r["volume_before_mm3"]
                 for r in last if r["volume_before_mm3"] > 0]
        s["stable_drift_t0_to_tlast_median"] = float(np.median(drift)) if drift else None
        nn = [r for r in new_rows if r["renderer"] == rend]
        s["new_lesion_sensitivity"] = float(np.mean([r["detected"] for r in nn])) if nn else None
        by_kind = defaultdict(list)
        for r in rr:
            by_kind[r["kind"]].append(r["measured_change_mm3"] / max(r["volume_before_mm3"], 1e-6))
        s["median_measured_rel_change_by_kind"] = {k: float(np.median(v))
                                                   for k, v in by_kind.items()}
        summary[rend] = s
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def real(args: argparse.Namespace) -> None:
    rows = []
    for pair in args.pairs.split(","):
        p0, p1 = pred(args.pred / pair / "t0"), pred(args.pred / pair / "real" / "t1")
        if p0 is None or p1 is None:
            continue
        seg = load(args.raw / pair / f"{pair}_seg.nii.gz").astype(np.int32)
        new = components(seg == 2)
        detected = [bool((p1 & (new == i)).any()) for i in range(1, new.max() + 1)]
        appeared = components(p1 & ~binary_dilation(p0, STRUCT_26))
        fp = sum(1 for i in range(1, appeared.max() + 1)
                 if not ((appeared == i) & (seg > 0)).any())
        rows.append({"pair": pair, "dice_t0": dice(p0, seg == 1), "dice_t1": dice(p1, seg > 0),
                     "new_lesions": len(detected), "new_detected": sum(detected),
                     "new_false_positives": fp})
        print(f"{pair}: done", flush=True)
    if not rows:
        raise SystemExit("no predictions found")
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "per_pair.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_new = sum(r["new_lesions"] for r in rows)
    summary = {"pairs": len(rows),
               "dice_t0_median": float(np.median([r["dice_t0"] for r in rows])),
               "dice_t1_median": float(np.median([r["dice_t1"] for r in rows])),
               "new_lesion_sensitivity": sum(r["new_detected"] for r in rows) / max(n_new, 1),
               "new_false_positives_per_pair": float(np.mean([r["new_false_positives"]
                                                              for r in rows]))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="source", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("--sim", type=Path, required=True)
    s.add_argument("--pred", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--margin", type=int, default=2, help="voxels around a lesion counted as its")
    r = sub.add_parser("real")
    r.add_argument("--raw", type=Path, required=True)
    r.add_argument("--pairs", required=True)
    r.add_argument("--pred", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    synthetic(args) if args.source == "synthetic" else real(args)


if __name__ == "__main__":
    main()
