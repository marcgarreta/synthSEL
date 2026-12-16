"""ISBI 2015 scarce-data experiment: training and test sets of one fold (one training patient).

Cross-sectional augmentation in the "one patient" setting of Salem et al. (2019) and the
smallest training fractions of CarveMix (Zhang X. et al., 2021) and Basaran et al. (2022):
a segmenter is trained on the sessions of a single ISBI patient, alone or with synthetic cases
made only from that patient's data, and tested on the sessions of the other four patients.

    real         the 4-5 real sessions of the patient
    carvemix     + the official CarveMix cases whose target and donor are sessions of that patient
    synth_carve  + synthSEL renders of exactly the same CarveMix masks (same case indices)

Only the cases present in both synthetic arms are used, so the two arms differ only in how the
lesion is drawn. Folders hold symlinks to the files (LST-AI's loader globs real directories).

    python scripts/msrepaint/msr_isbi_folds.py --isbi $MSR/native/isbi --arms $MSR/arms_native \\
        --out $MSR/isbi_folds --patient ISBI_01 --arm carvemix

Writes <out>/<patient>/<arm>/ and <out>/<patient>/test/ (with scans.json), and prints the counts.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

ARMS = ("real", "carvemix", "synth_carve")


def patient(name: str) -> str:
    return name.rsplit("_", 1)[0]


def link_case(src: Path, dst_root: Path, name: str) -> None:
    d = dst_root / name
    d.mkdir(parents=True, exist_ok=True)
    for key in ("flair", "t1", "seg"):
        f = d / f"{name}_{key}.nii.gz"
        if not f.exists():
            os.symlink(src / f"{name}_{key}.nii.gz", f)


def same_patient_cases(arms: Path, pat: str) -> list[tuple[str, str]]:
    """(CarveMix name, synthSEL name) of the cases of `pat` with a same-patient donor, both done."""
    plan = json.loads((arms / "carvemix_plan.json").read_text())
    out = []
    for name, a, b, _ in plan:
        if patient(a) != pat or patient(b) != pat:
            continue
        sc = "SC" + name[2:]
        if ((arms / "carvemix" / name / f"{name}_seg.nii.gz").exists()
                and (arms / "synth_carve" / sc / f"{sc}_seg.nii.gz").exists()):
            out.append((name, sc))
    return out


def build_test(isbi: Path, out: Path, pat: str) -> list[str]:
    names = [n for n in json.loads((isbi / "scans.json").read_text()) if patient(n) != pat]
    test = out / pat / "test"
    if not (test / "scans.json").exists():  # built once, atomically (folds share no test dir)
        tmp = Path(tempfile.mkdtemp(dir=out / pat, prefix=".test-"))
        for n in names:
            link_case(isbi / n, tmp, n)
        (tmp / "scans.json").write_text(json.dumps(names, indent=1))
        try:
            tmp.rename(test)
        except OSError:  # another job of the same fold won the race; its copy is identical
            pass
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--isbi", type=Path, required=True, help="msr_mni.py output of the isbi set")
    ap.add_argument("--arms", type=Path, required=True, help="root of the MSRepaint arms")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--patient", required=True, help="training patient, e.g. ISBI_01")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--min-synthetic", type=int, default=15,
                    help="refuse to build a synthetic arm with fewer cases than this")
    args = ap.parse_args()
    pat = args.patient
    (args.out / pat).mkdir(parents=True, exist_ok=True)

    own = [n for n in json.loads((args.isbi / "scans.json").read_text()) if patient(n) == pat]
    test = build_test(args.isbi, args.out, pat)
    cases = same_patient_cases(args.arms, pat)
    if args.arm != "real" and len(cases) < args.min_synthetic:
        raise SystemExit(f"{pat}: only {len(cases)} synthetic cases ready (render not finished?)")

    d = args.out / pat / args.arm
    if d.exists():
        raise SystemExit(f"{d} exists; remove it to rebuild")
    for n in own:
        link_case(args.isbi / n, d, n)
    if args.arm != "real":
        for cm, sc in cases:
            if args.arm == "carvemix":
                link_case(args.arms / "carvemix" / cm, d, cm)
            else:
                link_case(args.arms / "synth_carve" / sc, d, sc)
    (d / "cases.json").write_text(json.dumps(
        {"real": own, "synthetic": [c[0 if args.arm == "carvemix" else 1] for c in cases]
         if args.arm != "real" else [], "test": test}, indent=1))
    n_syn = len(cases) if args.arm != "real" else 0
    print(f"{pat} {args.arm}: {len(own)} real + {n_syn} synthetic for training, "
          f"{len(test)} test sessions of the other patients")


if __name__ == "__main__":
    main()
