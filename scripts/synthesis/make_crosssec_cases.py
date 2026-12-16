"""Build cross-sectional lesion segmentation cases (one FLAIR, all lesions labelled).

Cross-sectional downstream test (docs/design_cross_sectional.md): the same 3D U-Net as the
new-lesion test, trained on one scan at a time, tested on real scans.

    subset  the pairs of 25 % of the ImaginEM training patients (`subset_by_patient`, the same
            function and seed as the new-lesion arms), one name per line
    real    ImaginEM pairs of a split: follow-up FLAIR, label = all lesions (seg > 0). The masks
            fit the follow-up better than the baseline (scripts/data/check_label_timepoint.py)
    scans   a cache of single-scan datasets (scripts/data/prepare_scans.py: Open MS cross-sectional,
            MSLesSeg): FLAIR, label = all lesions
    synth   synthetic scans from new-lesion cases (scripts/synthesis/make_newlesion_cases.py synth): the
            synthetic follow-up FLAIR, label = real baseline lesions + inserted lesions; only
            the pairs listed in --only (the 25 % subset, so no label outside it is used)

    uv run python -I scripts/synthesis/make_crosssec_cases.py subset --cache $CACHE --out $XS/real25.txt
    uv run python -I scripts/synthesis/make_crosssec_cases.py real --cache $CACHE --split train --out $XS/real
    uv run python -I scripts/synthesis/make_crosssec_cases.py scans --cache $LUSTRE/openms_cross_cache \
        --split test --out $XS/openms
    uv run python -I scripts/synthesis/make_crosssec_cases.py synth --cache $CACHE --only $XS/real25.txt \
        --from $NL/synth_diffusion $NL/synth_diffusion_s1 --out $XS/synth_diffusion
"""

import argparse
import json
from pathlib import Path

import numpy as np

from synthsel.data.imaginem import load_cached
from synthsel.segmentation.newlesion import (
    list_cases,
    load_case,
    subset_by_patient,
    write_scan_case,
)


def split_of(cache: Path, split: str) -> list[str]:
    return json.loads((cache / "splits.json").read_text())[split]


def make_subset(args: argparse.Namespace) -> None:
    pairs = [Path(p) for p in split_of(args.cache, "train")]
    keep = [p.name for p in subset_by_patient(pairs, args.fraction, seed=args.seed)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(keep) + "\n")
    patients = {p.rsplit("_", 1)[0] for p in keep}
    print(f"{len(keep)} pairs of {len(patients)} patients -> {args.out}")


def make_real(args: argparse.Namespace) -> None:
    for name in split_of(args.cache, args.split):
        if (args.out / name / "meta.json").exists():
            continue
        pair = load_cached(args.cache, name, mmap=False)
        flair = np.asarray(pair.image[2], np.float32)  # follow-up FLAIR
        write_scan_case(args.out, name, flair, np.asarray(pair.seg) > 0, pair.spacing,
                        "imaginem/followup", {"pair": name})
    print(f"{len(list_cases(args.out))} cases in {args.out}")


def make_scans(args: argparse.Namespace) -> None:
    for name in split_of(args.cache, args.split):
        if (args.out / name / "meta.json").exists():
            continue
        scan = load_cached(args.cache, name, mmap=False)
        write_scan_case(args.out, name, np.asarray(scan.image[0], np.float32),
                        np.asarray(scan.seg) > 0, scan.spacing, f"scan/{args.cache.name}")
    print(f"{len(list_cases(args.out))} cases in {args.out}")


def make_synth(args: argparse.Namespace) -> None:
    only = set(args.only.read_text().split())
    n = 0
    for root in args.from_:
        for folder in list_cases(root):
            if folder.name not in only:
                continue
            case = load_case(folder, mmap=False)
            seed = int(case.meta.get("seed", 0))
            name = f"{folder.name}_v{seed}"
            if (args.out / name / "meta.json").exists():
                n += 1
                continue
            pair = load_cached(args.cache, folder.name, mmap=False)
            real = np.asarray(pair.lesions("baseline"))  # real lesions of the baseline scan
            if real.shape != case.label.shape:
                raise SystemExit(f"{folder}: grid {case.label.shape} vs cache {real.shape}")
            label = real | (case.label > 0)
            write_scan_case(args.out, name, np.asarray(case.image[1], np.float32), label,
                            case.spacing, case.meta["source"],
                            {"pair": folder.name, "variant": seed,
                             "n_new": case.meta.get("n_new")})
            n += 1
    print(f"{n} synthetic cases in {args.out} (from {len(args.from_)} folders, "
          f"{len(only)} pairs allowed)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=["subset", "real", "scans", "synth"])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0, help="subset seed")
    ap.add_argument("--only", type=Path, help="pair names allowed (synth)")
    ap.add_argument("--from", dest="from_", type=Path, nargs="+", help="new-lesion case folders")
    args = ap.parse_args()
    {"subset": make_subset, "real": make_real, "scans": make_scans,
     "synth": make_synth}[args.source](args)


if __name__ == "__main__":
    main()
