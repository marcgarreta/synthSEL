"""Realism of lesions inserted into healthy brains (LEMON) against real new MS lesions.

Each renderer's cases (`make_newlesion_cases.py synth` on the LEMON cache, ImaginEM donors) are
described lesion by lesion on FLAIR with the descriptors of `evaluation.longitudinal`
(contrast against a ring, texture, edge sharpness, volume) and compared with the real new
lesions of the ImaginEM test split (label 2, follow-up FLAIR): medians, Kolmogorov-Smirnov and
Wasserstein distance. FLAIR only, because LEMON has no T1 on the FLAIR grid.

    uv run python -I scripts/evaluation/evaluate_insertion.py --cache data/interim/imaginem_cache_1mm \
        --cases heuristic=data/newlesion/lemon_heuristic carvemix=data/newlesion/lemon_carvemix \
                diffusion=data/newlesion/lemon_diffusion --out results/insertion_lemon

Writes <out>/per_lesion.csv and <out>/summary.json.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from synthsel.data.imaginem import load_cached
from synthsel.dynamics.evolution import components
from synthsel.evaluation.longitudinal import compare_distributions, lesion_profile
from synthsel.segmentation.newlesion import list_cases, load_case

KEYS = ("flair_contrast", "flair_cv", "edge_sharpness", "volume_mm3")


def profiles(flair: np.ndarray, label: np.ndarray, spacing) -> list[dict]:
    img = np.stack([flair, np.zeros_like(flair)])
    brain = flair != 0
    lab = components(label)
    return [lesion_profile(img, lab == k, brain, tuple(spacing))
            for k in range(1, int(lab.max()) + 1) if (lab == k).sum() >= 3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, required=True, help="ImaginEM cache (real reference)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cases", nargs="+", required=True, help="renderer=folder of cases")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    real = []
    for name in json.loads((args.cache / "splits.json").read_text())[args.split]:
        p = load_cached(args.cache, name, mmap=False)
        for d in profiles(p.image[2].astype(np.float32), p.seg == 2, p.spacing):
            real.append(d)
            rows.append({"source": "real_imaginem", "case": name, **d})
    summary = {"n_real": len(real), "renderers": {}}
    for spec in args.cases:
        renderer, folder = spec.split("=", 1)
        synth = []
        for f in list_cases(folder):
            c = load_case(f, mmap=False)
            spacing = c.meta.get("spacing", (1.0, 1.0, 1.0))
            for d in profiles(c.image[1].astype(np.float32), c.label > 0, spacing):
                synth.append(d)
                rows.append({"source": renderer, "case": c.name, **d})
        summary["renderers"][renderer] = {
            "n_cases": len(list_cases(folder)), "n_lesions": len(synth),
            "realism": compare_distributions(real, synth, KEYS)}
        print(renderer, len(synth), "lesions", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "per_lesion.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({r: {k: round(v["ks"], 2) for k, v in s["realism"].items()}
                      for r, s in summary["renderers"].items()}))


if __name__ == "__main__":
    main()
