"""Audit the raw datasets: header metadata of every image, lesion statistics, rater agreement.

Complements explore_datasets.py (FLAIR lesion statistics) with what a dataset description needs:
native resolution and matrix of every contrast and time point, data type, orientation, the
preprocessing visible in the files (skull stripping, common grid), and, where several raters
exist, their agreement. Writes one CSV per dataset to --out and prints a summary.

    uv run python -I scripts/data/audit_datasets.py isbi2015 --raw data/raw/isbi2015/training
    uv run python -I scripts/data/audit_datasets.py msseg2 --raw data/raw/msseg2_longitudinal
    uv run python -I scripts/data/audit_datasets.py openms_long --raw data/raw/openms_longitudinal
    uv run python -I scripts/data/audit_datasets.py openms_cross \
        --raw data/raw/openms_cross_sectional
    uv run python -I scripts/data/audit_datasets.py imaginem --raw data/raw/imaginem_longitudinal
    uv run python -I scripts/data/audit_datasets.py lemon --raw data/raw/lemon
    uv run python -I scripts/data/audit_datasets.py mslesseg \
        --raw "$LUSTRE/mslesseg/raw/MSLesSeg Dataset"
"""

import argparse
import collections
import csv
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import generate_binary_structure, label

STRUCT_26 = generate_binary_structure(3, 3)


def header(path: Path) -> dict:
    """Metadata from the header only (the voxel data are not read)."""
    img = nib.load(path)
    h = img.header
    return {
        "shape": "x".join(map(str, img.shape[:3])),
        "voxel_mm": "x".join(f"{float(z):.3g}" for z in h.get_zooms()[:3]),
        "dtype": str(h.get_data_dtype()),
        "axcodes": "".join(nib.aff2axcodes(img.affine)),
        "descrip": h["descrip"].tobytes().rstrip(b"\0 ").decode("latin-1"),
    }


def load_bool(path: Path) -> tuple[np.ndarray, float]:
    img = nib.load(path)
    return np.asanyarray(img.dataobj) > 0, float(np.prod(img.header.get_zooms()[:3]))


def lesions(mask: np.ndarray, vox_mm3: float) -> dict:
    n = label(mask, structure=STRUCT_26)[1]
    return {"n_lesions": n, "lesion_mm3": round(float(mask.sum() * vox_mm3), 1)}


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return round(float(2 * (a & b).sum() / s), 3) if s else float("nan")


def brain_mm3(img_path: Path) -> float:
    """Brain volume of a skull-stripped image: non-zero voxels."""
    m, v = load_bool(img_path)
    return float(m.sum() * v)


# ---------------------------------------------------------------------------- datasets


def isbi2015(raw: Path) -> list[dict]:
    rows = []
    for sdir in sorted(raw.glob("training0*")):
        tps = sorted(
            {re.match(r".*_(\d\d)_", p.name).group(1) for p in (sdir / "masks").glob("*.nii")}
        )
        for tp in tps:
            r = {"patient": sdir.name, "timepoint": tp}
            for c in ("flair", "mprage", "t2", "pd"):
                hh = header(sdir / "orig" / f"{sdir.name}_{tp}_{c}.nii.gz")
                r[f"{c}_orig_shape"], r[f"{c}_orig_voxel"] = hh["shape"], hh["voxel_mm"]
            pp = sdir / "preprocessed" / f"{sdir.name}_{tp}_flair_pp.nii"
            hh = header(pp)
            r["pp_shape"], r["pp_voxel"] = hh["shape"], hh["voxel_mm"]
            brain = brain_mm3(pp)
            m1, v = load_bool(sdir / "masks" / f"{sdir.name}_{tp}_mask1.nii")
            m2, _ = load_bool(sdir / "masks" / f"{sdir.name}_{tp}_mask2.nii")
            for k, m in (("r1", m1), ("r2", m2)):
                s = lesions(m, v)
                r[f"{k}_n_lesions"], r[f"{k}_lesion_mm3"] = s["n_lesions"], s["lesion_mm3"]
                r[f"{k}_load_pct"] = round(100 * s["lesion_mm3"] / brain, 3)
            r["dice_r1_r2"], r["brain_mm3"] = dice(m1, m2), round(brain)
            rows.append(r)
    return rows


def msseg2(raw: Path) -> list[dict]:
    scanners = {}
    with open(raw / "scanners.csv") as f:
        for s in csv.DictReader(f):
            scanners[(s["patient"], s["time"])] = (
                f"{s['device_manufacturer']} {s['device_model']} {s['device_field_strength']}T"
            )
    rows = []
    for pdir in sorted(p for p in raw.iterdir() if p.is_dir()):
        r = {"patient": pdir.name}
        for t in ("time01", "time02"):
            hh = header(pdir / f"flair_{t}_on_middle_space.nii.gz")
            r[f"{t}_shape"], r[f"{t}_voxel"] = hh["shape"], hh["voxel_mm"]
            r[f"{t}_scanner"] = scanners.get((pdir.name, t), "")
        gt, v = load_bool(pdir / "ground_truth.nii.gz")
        r.update(lesions(gt, v))
        for e in range(1, 5):
            m, _ = load_bool(pdir / f"ground_truth_expert{e}.nii.gz")
            r[f"expert{e}_mm3"] = round(float(m.sum() * v), 1)
            r[f"expert{e}_dice_vs_consensus"] = dice(m, gt)
        rows.append(r)
    return rows


def openms_long(raw: Path) -> list[dict]:
    demo = {d["patient_id"]: d for d in csv.DictReader(open(raw / "patient_info.csv"))}
    rows = []
    for pdir in sorted(raw.glob("patient[0-9]*"), key=lambda p: int(p.name[7:])):
        pid = pdir.name[7:]
        r = {
            "patient": pdir.name,
            "days_between": demo[pid]["days_between_studies"],
            "age": demo[pid]["age"],
            "sex": demo[pid]["sex"],
            "ms_type": demo[pid]["ms_type"],
        }
        for s in ("study1", "study2"):
            for c in ("FLAIR", "T1W", "T2W"):
                f = pdir / "raw" / f"{pdir.name}_{s}_{c}.nii.gz"
                if f.exists():
                    hh = header(f)
                    r[f"{s}_{c}_raw_shape"], r[f"{s}_{c}_raw_voxel"] = hh["shape"], hh["voxel_mm"]
        hh = header(pdir / f"{pdir.name}_study1_FLAIRreg.nii.gz")
        r["reg_shape"], r["reg_voxel"] = hh["shape"], hh["voxel_mm"]
        gt, v = load_bool(pdir / f"{pdir.name}_gt.nii.gz")
        brain, _ = load_bool(pdir / f"{pdir.name}_brainmask.nii.gz")
        r.update(lesions(gt, v))
        r["change_load_pct"] = round(100 * float(gt.sum()) / float(brain.sum()), 3)
        rows.append(r)
    return rows


def openms_cross(raw: Path) -> list[dict]:
    demo = {d["patient_id"].zfill(2): d for d in csv.DictReader(open(raw / "patient_info.csv"))}
    rows = []
    for pdir in sorted((raw / "raw").glob("patient*")):
        pid = pdir.name[7:]
        r = {
            "patient": pdir.name,
            **{k: demo[pid][k] for k in ("age", "sex", "ms_type", "edss", "criteria")},
        }
        for f in sorted(pdir.glob("*.nii.gz")):
            hh = header(f)
            c = f.name.replace(".nii.gz", "")
            r[f"{c}_raw_shape"], r[f"{c}_raw_voxel"], r[f"{c}_raw_dtype"] = (
                hh["shape"],
                hh["voxel_mm"],
                hh["dtype"],
            )
        rows.append(r)
    return rows


def imaginem(raw: Path) -> list[dict]:
    rows = []
    for pdir in sorted(p for p in raw.iterdir() if p.is_dir()):
        r = {"pair": pdir.name}
        hs = {
            f.name.replace(pdir.name + "_", "").replace(".nii.gz", ""): header(f)
            for f in sorted(pdir.glob("*.nii.gz"))
        }
        r["grids_equal"] = len({(h["shape"], h["voxel_mm"]) for h in hs.values()}) == 1
        h0 = hs["flair_baseline"]
        r.update(
            {
                "shape": h0["shape"],
                "voxel_mm": h0["voxel_mm"],
                "dtype": h0["dtype"],
                "axcodes": h0["axcodes"],
            }
        )
        for k, h in hs.items():
            r[f"descrip_{k}"] = h["descrip"]
        for k in ("flair_baseline", "flair_followup", "t1_baseline", "t1_followup"):
            d = np.asanyarray(nib.load(pdir / f"{pdir.name}_{k}.nii.gz").dataobj)
            r[f"max_{k}"] = round(float(d.max()), 2)
        rows.append(r)
    return rows


def mslesseg(raw: Path) -> list[dict]:
    rows = []
    for split in ("train", "test"):
        for pdir in sorted((raw / split).glob("P*"), key=lambda p: int(p.name[1:])):
            tps = sorted(d for d in pdir.iterdir() if d.is_dir()) or [pdir]
            for d in tps:
                stem = f"{pdir.name}_{d.name}" if d != pdir else pdir.name
                r = {
                    "split": split,
                    "patient": pdir.name,
                    "timepoint": d.name if d != pdir else "T1",
                    "n_timepoints": len(tps),
                }
                for c in ("FLAIR", "T1", "T2"):
                    f = d / f"{stem}_{c}.nii.gz"
                    if f.exists():
                        hh = header(f)
                        r[f"{c}_shape"], r[f"{c}_voxel"] = hh["shape"], hh["voxel_mm"]
                m, v = load_bool(d / f"{stem}_MASK.nii.gz")
                r.update(lesions(m, v))
                brain = brain_mm3(d / f"{stem}_FLAIR.nii.gz")
                r["brain_mm3"], r["load_pct"] = (
                    round(brain),
                    round(100 * r["lesion_mm3"] / brain, 3),
                )
                rows.append(r)
    return rows


def lemon(raw: Path) -> list[dict]:
    """LEMON healthy adults: the subjects listed in selected_young_highres_flair.txt."""
    demo = {d["ID"]: d for d in csv.DictReader(open(raw / "Participants_LEMON.csv"))}
    rows = []
    for s in (raw / "selected_young_highres_flair.txt").read_text().split():
        anat = raw / "MRI_Raw" / s / "ses-01" / "anat"
        r = {
            "subject": s,
            "age": demo[s]["Age"],
            "sex": {"1": "F", "2": "M"}[demo[s]["Gender_ 1=female_2=male"]],
        }
        for c, f in (("flair", "acq-highres_FLAIR"), ("t1w", "acq-mp2rage_T1w")):
            hh = header(anat / f"{s}_ses-01_{f}.nii.gz")
            r[f"{c}_shape"], r[f"{c}_voxel"] = hh["shape"], hh["voxel_mm"]
            r[f"{c}_axcodes"] = hh["axcodes"]
        m, _ = load_bool(anat / f"{s}_ses-01_acq-highres_FLAIR.nii.gz")
        r["flair_nonzero_pct"] = round(100 * float(m.mean()), 1)  # ~100 % = not skull-stripped
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------- summary


def describe(rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    print(f"rows: {len(rows)}")
    for k in keys:
        vals = [r.get(k, "") for r in rows]
        numeric = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        nums = [float(v) for v in numeric if not np.isnan(float(v))]
        if len(numeric) == len(vals) and nums:
            a = np.array(nums)
            undefined = f"; undefined in {len(vals) - len(nums)}" if len(nums) < len(vals) else ""
            print(
                f"  {k}: {a.mean():.3f} ± {a.std(ddof=1) if a.size > 1 else 0:.3f} "
                f"({a.min():.3f} to {a.max():.3f}); median {np.median(a):.3f}{undefined}"
            )
        else:
            c = collections.Counter(map(str, vals))
            if len(c) <= 12:
                print(f"  {k}: " + "; ".join(f"{v} ({n})" for v, n in c.most_common()))
            else:
                print(f"  {k}: {len(c)} distinct values")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "dataset",
        choices=[
            "isbi2015",
            "msseg2",
            "openms_long",
            "openms_cross",
            "imaginem",
            "mslesseg",
            "lemon",
        ],
    )
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("docs/T2/audit"))
    args = ap.parse_args()
    rows = globals()[args.dataset](args.raw)
    args.out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / f"{args.dataset}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"== {args.dataset}")
    describe(rows)


if __name__ == "__main__":
    main()
