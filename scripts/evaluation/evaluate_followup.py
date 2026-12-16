"""Evaluate simulated follow-ups: known change against measured change, and lesion realism.

    uv run python -I scripts/evaluation/evaluate_followup.py --sim data/synthetic/followup \
        --out results/followup

For every simulated pair, renderer and step:
- per lesion, the inserted volume change (from the masks) is compared with the change measured
  on the images by (a) a local intensity threshold and (b) the Jacobian of a demons
  registration, the standard SEL measurement; enlarging-lesion detection is scored against
  the known "grow" label;
- synthetic new lesions are compared with the real new lesions (ImaginEM label 2) of the same
  pairs on intensity descriptors.

Writes <out>/per_lesion.csv, <out>/summary.json.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

from synthsel.data.imaginem import load_cached
from synthsel.dynamics.evolution import components
from synthsel.evaluation import longitudinal as ev


def load(path: Path, meta: dict, key: str | None) -> np.ndarray:
    """NIfTI -> cropped array on the cache grid, z-scored with the baseline statistics."""
    vol = np.asanyarray(nib.load(path).dataobj).astype(np.float32)
    sl = tuple(slice(o, o + s) for o, s in zip(meta["offset"], meta["crop_shape"], strict=True))
    vol = vol[sl]
    if key is None:
        return vol
    s = meta["zscore"][key]
    return np.where(vol != 0, (vol - s["mean"]) / s["std"], 0.0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sim", type=Path, default=Path("data/synthetic/followup"))
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--out", type=Path, default=Path("results/followup"))
    ap.add_argument("--max-stable", type=int, default=15,
                    help="stable lesions per pair and step measured (controls)")
    ap.add_argument("--no-jacobian", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    profiles = defaultdict(list)  # renderer -> synthetic new-lesion profiles; "real" -> real
    for folder in sorted(p for p in args.sim.iterdir() if (p / "changes.json").exists()):
        rec = json.loads((folder / "changes.json").read_text())
        pair = load_cached(args.cache, rec["pair"], mmap=False)
        meta = {**pair.meta, "crop_shape": pair.seg.shape}
        spacing = tuple(rec["spacing"])
        voxel = float(np.prod(spacing))
        rng = np.random.default_rng(0)
        # real new lesions of this pair (label 2 at follow-up) for the realism reference
        real_img = pair.image[2:4].astype(np.float32)
        real_brain = real_img[0] != 0
        new_real = components(pair.seg == 2)
        for lid in range(1, new_real.max() + 1):
            m = new_real == lid
            if m.sum() >= 5:
                profiles["real"].append(ev.lesion_profile(real_img, m, real_brain, spacing))

        labels = [load(folder / "t0_labels.nii.gz", meta, None).astype(np.int32)]
        for k in range(1, rec["steps"] + 1):
            labels.append(load(folder / f"t{k}_labels.nii.gz", meta, None).astype(np.int32))
        by_step = defaultdict(list)
        for c in rec["changes"]:
            by_step[c["step"]].append(c)

        # lesions measured at each step, chosen once per pair so that every renderer is evaluated on
        # the same lesion-steps (the stable controls are a random subset of --max-stable lesions)
        keeps = {}
        for k in range(1, rec["steps"] + 1):
            stable = [c for c in by_step[k] if c["kind"] == "stable"]
            keeps[k] = {c["lesion"] for c in by_step[k] if c["kind"] in ("grow", "shrink")}
            keeps[k] |= {c["lesion"] for c in rng.permutation(stable)[: args.max_stable]}

        for renderer in rec["renderers"]:
            imgs = [np.stack([load(folder / "t0_flair.nii.gz", meta, "flair_baseline"),
                              load(folder / "t0_t1.nii.gz", meta, "t1_baseline")])]
            for k in range(1, rec["steps"] + 1):
                imgs.append(np.stack([
                    load(folder / f"t{k}_{renderer}_flair.nii.gz", meta, "flair_baseline"),
                    load(folder / f"t{k}_{renderer}_t1.nii.gz", meta, "t1_baseline")]))
            brain = imgs[0][0] != 0
            for k in range(1, rec["steps"] + 1):
                changes = by_step[k]
                keep = keeps[k]
                for c in changes:
                    if c["kind"] == "new":
                        m = labels[k] == c["lesion"]
                        if m.sum() >= 5:
                            profiles[renderer].append(ev.lesion_profile(imgs[k], m, brain,
                                                                         spacing))
                        continue
                    if c["lesion"] not in keep:
                        continue
                    before, after = labels[k - 1] == c["lesion"], labels[k] == c["lesion"]
                    thr = ev.lesion_threshold(imgs[k - 1][0], before, brain)
                    seed = before & after
                    mb = ev.measured_volume(imgs[k - 1][0], seed, brain, thr)
                    ma = ev.measured_volume(imgs[k][0], seed, brain, thr)
                    row = {"pair": rec["pair"], "renderer": renderer, "step": k,
                           "lesion": c["lesion"], "kind": c["kind"],
                           "volume_before_mm3": c["volume_before_mm3"],
                           "inserted_change_mm3": c["volume_after_mm3"] - c["volume_before_mm3"],
                           "distance_mm": c["distance_mm"],
                           "measured_change_thr_mm3": float(ma.sum() - mb.sum()) * voxel}
                    if not args.no_jacobian:
                        row["measured_change_jac_mm3"] = ev.jacobian_expansion(
                            imgs[k - 1][0], imgs[k][0], before | after, spacing)
                    rows.append(row)
        print(f"{rec['pair']}: done", flush=True)

    if not rows:
        raise SystemExit("no simulated pairs found")
    with open(args.out / "per_lesion.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for renderer in sorted({r["renderer"] for r in rows}):
        rr = [r for r in rows if r["renderer"] == renderer]
        ins = np.asarray([r["inserted_change_mm3"] for r in rr])
        s = {"n_lesions": len(rr)}
        for method in ("thr", "jac"):
            key = f"measured_change_{method}_mm3"
            if key not in rr[0]:
                continue
            meas = np.asarray([r[key] for r in rr])
            s[f"agreement_{method}"] = ev.change_agreement(ins, meas)
            s[f"detection_{method}"] = ev.detection_table(
                ins, meas, np.asarray([r["volume_before_mm3"] for r in rr]))
        s["realism_new_lesions"] = ev.compare_distributions(profiles["real"], profiles[renderer])
        summary[renderer] = s
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
