"""Describe MSSEG-2, Open MS and ImaginEM (FLAIR only) with state-of-the-art variables.

Per patient: shape, voxel size, lesion count (26-connectivity), lesion volume and, where a
brain mask exists, lesion load as % of brain volume. Writes one CSV per dataset and a
markdown summary to --out.

    uv run python -I scripts/data/explore_datasets.py --raw data/raw --out docs/T2
    uv run python -I scripts/data/explore_datasets.py --only imaginem   # one dataset, CSV only
"""

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import generate_binary_structure, label

STRUCT_26 = generate_binary_structure(3, 3)


def header_info(path: Path) -> tuple[tuple[int, ...], tuple[float, ...]]:
    img = nib.load(path)  # header only, the voxel data is not read
    return img.shape, tuple(round(float(z), 3) for z in img.header.get_zooms())


def lesion_stats(mask_path: Path) -> dict:
    """Count 26-connected lesions and their volume in mm3 from a binary mask."""
    img = nib.load(mask_path)
    mask = np.asanyarray(img.dataobj) > 0
    voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
    labels, n = label(mask, structure=STRUCT_26)
    sizes = np.bincount(labels.ravel())[1:] * voxel_mm3
    return {
        "n_lesions": n,
        "lesion_mm3": round(float(mask.sum() * voxel_mm3), 1),
        "median_lesion_mm3": round(float(np.median(sizes)), 1) if n else 0.0,
        "voxel_mm3": voxel_mm3,
    }


def brain_mm3(mask_path: Path) -> float:
    img = nib.load(mask_path)
    return float((np.asanyarray(img.dataobj) > 0).sum() * np.prod(img.header.get_zooms()[:3]))


def vendor(name: str) -> str:
    low = name.lower()
    for key, clean in (("philips", "Philips"), ("siemens", "Siemens"), ("ge ", "GE")):
        if key in low:
            return clean
    return name


def patient_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir())


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def msseg2(raw: Path) -> list[dict]:
    root = raw / "msseg2_longitudinal"  # v2 masks (12 of 40 corrected after the first release)
    scanners = {(r["patient"], r["time"]): r for r in read_csv(root / "scanners.csv")}
    rows = []
    for pdir in patient_dirs(root):
        shape, zooms = header_info(pdir / "flair_time01_on_middle_space.nii.gz")
        row: dict = {"patient": pdir.name, "shape": "x".join(map(str, shape)),
               "voxel_mm": "x".join(map(str, zooms))}
        row |= {k: v for k, v in lesion_stats(pdir / "ground_truth.nii.gz").items()
                if k != "voxel_mm3"}
        for t in ("time01", "time02"):
            s = scanners[(pdir.name, t)]
            row[f"scanner_{t}"] = (f"{vendor(s['device_manufacturer'])} {s['device_model']} "
                                   f"{s['device_field_strength']}T")
        row["same_scanner"] = row["scanner_time01"] == row["scanner_time02"]
        rows.append(row)
    return rows


def openms_cross(raw: Path) -> list[dict]:
    root = raw / "openms_cross_sectional"
    info = {int(r["patient_id"]): r for r in read_csv(root / "patient_info.csv")}
    rows = []
    for pdir in patient_dirs(root / "coregistered"):
        shape, zooms = header_info(pdir / "FLAIR.nii.gz")
        stats = lesion_stats(pdir / "consensus_gt.nii.gz")
        brain = brain_mm3(pdir / "brainmask.nii.gz")
        meta = info[int(pdir.name[-2:])]
        rows.append({
            "patient": pdir.name, "shape": "x".join(map(str, shape)),
            "voxel_mm": "x".join(map(str, zooms)),
            "n_lesions": stats["n_lesions"], "lesion_mm3": stats["lesion_mm3"],
            "median_lesion_mm3": stats["median_lesion_mm3"],
            "brain_mm3": round(brain), "lesion_load_pct": round(100 * stats["lesion_mm3"] / brain, 3),
            "age": meta["age"], "sex": meta["sex"], "ms_type": meta["ms_type"], "edss": meta["edss"],
        })
    return rows


def openms_long(raw: Path) -> list[dict]:
    root = raw / "openms_longitudinal"  # muschellij2 layout: patientN/patientN_<file>
    info = {int(r["patient_id"]): r for r in read_csv(root / "demographics.csv")}
    rows = []
    for pdir in sorted((p for p in root.glob("patient*") if p.is_dir()), key=lambda p: int(p.name[7:])):
        n, f = int(pdir.name[7:]), f"{pdir.name}_"
        shape, zooms = header_info(pdir / f"{f}study1_FLAIRreg.nii.gz")
        shape2, _ = header_info(pdir / f"{f}study2_FLAIRreg.nii.gz")
        stats = lesion_stats(pdir / f"{f}gt.nii.gz")  # binary change mask, no direction encoded
        brain = brain_mm3(pdir / f"{f}brainmask.nii.gz")
        meta = info[n]
        rows.append({
            "patient": f"patient{n:02d}", "shape": "x".join(map(str, shape)),
            "voxel_mm": "x".join(map(str, zooms)), "same_shape_studies": shape == shape2,
            "days_between": int(meta["days_between_studies"]),
            "n_change_regions": stats["n_lesions"], "change_mm3": stats["lesion_mm3"],
            "median_change_mm3": stats["median_lesion_mm3"],
            "change_pct_brain": round(100 * stats["lesion_mm3"] / brain, 3),
            "age_first_study": meta["patient_age_at_first_study"], "sex": meta["sex"],
            "ms_type": meta["ms_type"],
        })
    return rows


def imaginem(raw: Path) -> list[dict]:
    """ImaginEM (delivered as NEW_LESIONS_IMAGINEM): one row per baseline/follow-up pair.

    A patient can have several pairs.

    The seg mask has 1 = pre-existing (basal) lesion and 2 = new lesion. Brain volume is the
    non-zero part of the baseline FLAIR, which is released skull-stripped.
    """
    root = raw / "imaginem_longitudinal"
    rows = []
    for pdir in patient_dirs(root):
        n = pdir.name
        files = {k: pdir / f"{n}_{k}.nii.gz"
                 for k in ("flair_baseline", "flair_followup", "t1_baseline", "t1_followup", "seg")}
        shape, zooms = header_info(files["seg"])
        same_grid = all(header_info(f) == (shape, zooms) for f in files.values())
        seg_img = nib.load(files["seg"])
        seg = np.rint(np.asanyarray(seg_img.dataobj)).astype(np.int16)
        voxel_mm3 = float(np.prod(seg_img.header.get_zooms()[:3]))
        brain = float((np.asanyarray(nib.load(files["flair_baseline"]).dataobj) != 0).sum()
                      * voxel_mm3)
        row: dict = {"pair": n, "patient": n.rsplit("_", 1)[0], "cohort": n.split("_")[0],
                     "shape": "x".join(map(str, shape)), "voxel_mm": "x".join(map(str, zooms)),
                     "same_grid_all_files": same_grid,
                     "labels": "/".join(map(str, np.unique(seg))), "brain_mm3": round(brain)}
        for lab, name in ((1, "basal"), (2, "new")):
            m = seg == lab
            _, k = label(m, structure=STRUCT_26)
            row[f"n_{name}"] = k
            row[f"{name}_mm3"] = round(float(m.sum() * voxel_mm3), 1)
        row["basal_load_pct"] = round(100 * row["basal_mm3"] / brain, 3)
        rows.append(row)
    return rows


def ms(rows: list[dict], key: str, nd: int = 2) -> str:
    v = np.array([float(r[key]) for r in rows])
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f} ({v.min():.{nd}f} to {v.max():.{nd}f})"


def count(rows: list[dict], key: str) -> str:
    vals, n = np.unique([str(r[key]) for r in rows], return_counts=True)
    return ", ".join(f"{v}: {c}" for v, c in sorted(zip(vals, n, strict=True), key=lambda x: -x[1]))


def summary(sets: dict[str, list[dict]]) -> str:
    ms2, cross, long_ = sets["msseg2"], sets["openms_cross"], sets["openms_long"]
    out = ["# Dataset summary (FLAIR only)", "",
           "Mean ± SD (min to max). Lesions counted with 26-connectivity.", ""]
    out += ["## MSSEG-2 (training set with public masks)", "",
            f"- Patients: {len(ms2)}, two time points each",
            f"- Voxel size (mm): {count(ms2, 'voxel_mm')}",
            f"- Matrix: {count(ms2, 'shape')}",
            f"- New lesions per patient: {ms(ms2, 'n_lesions', 1)}",
            f"- New-lesion volume per patient (mm3): {ms(ms2, 'lesion_mm3', 0)}",
            f"- Same scanner at both time points: {count(ms2, 'same_scanner')}",
            f"- Scanner (time01): {count(ms2, 'scanner_time01')}",
            "- Note: masks contain new lesions only, so this is not total lesion load.", ""]
    out += ["## Open MS cross-sectional", "",
            f"- Patients: {len(cross)}, one time point",
            f"- Voxel size (mm): {count(cross, 'voxel_mm')}",
            f"- Matrix: {count(cross, 'shape')}",
            f"- Lesions per patient: {ms(cross, 'n_lesions', 1)}",
            f"- Lesion volume (mm3): {ms(cross, 'lesion_mm3', 0)}",
            f"- Lesion load (% of brain volume): {ms(cross, 'lesion_load_pct', 3)}",
            f"- MS type: {count(cross, 'ms_type')}", f"- Sex: {count(cross, 'sex')}",
            f"- Age: {ms(cross, 'age', 1)}", ""]
    out += ["## Open MS longitudinal", "",
            f"- Patients: {len(long_)}, two time points each",
            f"- Voxel size (mm): {count(long_, 'voxel_mm')}",
            f"- Days between studies: {ms(long_, 'days_between', 0)}",
            f"- Change regions per patient: {ms(long_, 'n_change_regions', 1)}",
            f"- Change volume (mm3): {ms(long_, 'change_mm3', 0)}",
            f"- Change volume (% of brain): {ms(long_, 'change_pct_brain', 3)}",
            f"- MS type: {count(long_, 'ms_type')}", f"- Sex: {count(long_, 'sex')}",
            "- Note: the mask is binary (0/1), it marks change but not its direction.", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("docs/T2"))
    ap.add_argument("--only", choices=["imaginem"],
                    help="compute this dataset only and write its CSV, without the summary")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.only == "imaginem":
        write_csv(imaginem(args.raw), args.out / "imaginem_per_pair.csv")
        return
    sets = {"msseg2": msseg2(args.raw), "openms_cross": openms_cross(args.raw),
            "openms_long": openms_long(args.raw)}
    for name, rows in sets.items():
        write_csv(rows, args.out / f"{name}_per_patient.csv")
    (args.out / "dataset_summary.md").write_text(summary(sets))
    print((args.out / "dataset_summary.md").read_text())


if __name__ == "__main__":
    main()
