"""Copy-paste (CarveMix-style) lesion synthesis on ImaginEM baseline FLAIR.

Lesions of other patients (label 1 = pre-existing lesions, baseline FLAIR) are pasted into one
recipient pair. Writes, to --out/<recipient>/:

    flair_synth.nii.gz     synthetic FLAIR, on the recipient's original intensity scale
    pasted_lesions.nii.gz  pasted lesions only, labelled 1..N (index in the JSON)
    all_lesions.nii.gz     binary: recipient's own lesions (labels 1 and 2) plus pasted ones
    copy_paste.json        parameters, donors, and one record per pasted lesion

and a figure to --figure.

    uv run --extra viz python -I scripts/synthesis/copy_paste_imaginem.py --recipient TTO_04_05 --n-lesions 10
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, find_objects

from synthsel.plotting import mark_orientation, to_ras
from synthsel.synthesis import copy_paste as cp


def load(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(path)
    return np.asanyarray(img.dataobj).astype(np.float32), img


def pair_files(root: Path, pair: str) -> dict[str, Path]:
    return {k: root / pair / f"{pair}_{k}.nii.gz" for k in ("flair_baseline", "t1_baseline", "seg")}


def pick_donors(csv_path: Path, recipient: str, n: int, rng: np.random.Generator) -> list[str]:
    """One random pair per patient, never the recipient's own patient."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    own = recipient.rsplit("_", 1)[0]
    by_patient: dict[str, list[str]] = {}
    for r in rows:
        if r["patient"] != own:
            by_patient.setdefault(r["patient"], []).append(r["pair"])
    patients = rng.permutation(sorted(by_patient))[:n]
    return [str(rng.choice(by_patient[p])) for p in patients]


def figure(orig: np.ndarray, synth: np.ndarray, pasted: np.ndarray, own: np.ndarray,
           affine: np.ndarray, title: str, path: Path) -> None:
    """Three rows (slices through the largest pasted lesions): before, after, after + contours."""
    o, _ = to_ras(orig, affine)
    s, _ = to_ras(synth, affine)
    p, _ = to_ras(pasted.astype(np.int16), affine)
    w, _ = to_ras(own.astype(np.uint8), affine)
    sizes = np.bincount(p.ravel())[1:]
    order = np.argsort(sizes)[::-1]
    slices: list[int] = []
    for idx in order:
        z = int(np.argwhere(p == idx + 1)[:, 2].mean().round())
        if all(abs(z - q) > 4 for q in slices):
            slices.append(z)
        if len(slices) == 3:
            break
    vmax = np.percentile(o[o > 0], 99.5)
    fig, ax = plt.subplots(len(slices), 4, figsize=(15, 4 * len(slices)), squeeze=False)
    for row, z in enumerate(slices):
        lesion_ids = [i for i in np.unique(p[:, :, z]) if i > 0]
        big = max(lesion_ids, key=lambda i: (p[:, :, z] == i).sum())
        box = find_objects((p[:, :, z] == big).astype(np.int8))[0]
        cy, cx = (box[0].start + box[0].stop) // 2, (box[1].start + box[1].stop) // 2
        h = 22
        crop = (slice(max(cy - h, 0), cy + h), slice(max(cx - h, 0), cx + h), z)
        panels = [(o[:, :, z], "Original"), (s[:, :, z], "Copy-paste"),
                  (s[:, :, z], "Copy-paste + masks"), (s[crop], f"Zoom on lesion {big}")]
        for col, (img, name) in enumerate(panels):
            a = ax[row, col]
            a.imshow(np.rot90(img), cmap="gray", vmin=0, vmax=vmax)
            if col >= 2:
                sel = (slice(None), slice(None), z) if col == 2 else crop
                a.contour(np.rot90(p[sel] > 0), levels=[0.5], colors="red", linewidths=0.8)
                a.contour(np.rot90(w[sel] > 0), levels=[0.5], colors="deepskyblue",
                          linewidths=0.6)
            if col < 3:
                mark_orientation(a)
            a.set_title(f"{name} (z = {z})" if col == 0 else name, fontsize=10)
            a.axis("off")
    fig.suptitle(f"{title}\nred: pasted lesions, blue: the recipient's own lesions", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw/imaginem_longitudinal"))
    ap.add_argument("--pairs-csv", type=Path, default=Path("docs/T2/imaginem_per_pair.csv"))
    ap.add_argument("--recipient", default="TTO_04_05")
    ap.add_argument("--n-lesions", type=int, default=10)
    ap.add_argument("--n-donors", type=int, default=4, help="most donors tried")
    ap.add_argument("--min-mm3", type=float, default=10.0)
    ap.add_argument("--max-mm3", type=float, default=3000.0)
    ap.add_argument("--margin-mm", type=float, nargs=2, default=(1.0, 3.0))
    ap.add_argument("--max-csf-fraction", type=float, default=0.1)
    ap.add_argument("--min-contrast", type=float, default=0.5,
                    help="skip donor lesions fainter than this (brain SDs over a ring around it)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic/copy_paste"))
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rf = pair_files(args.raw, args.recipient)
    flair, img = load(rf["flair_baseline"])
    t1, _ = load(rf["t1_baseline"])
    seg = np.rint(load(rf["seg"])[0]).astype(np.int16)
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    brain = flair != 0
    z_rec, mean, std = cp.zscore(flair, brain)
    csf = cp.csf_mask(t1, brain)
    own = seg > 0
    forbidden = binary_dilation(own, cp.STRUCT_26, iterations=2)

    image, pasted = z_rec, np.zeros(seg.shape, np.int16)
    records: list[cp.PastedLesion] = []
    donors_used = []
    for donor in pick_donors(args.pairs_csv, args.recipient, args.n_donors, rng):
        if len(records) >= args.n_lesions:
            break
        t0 = time.time()
        df = pair_files(args.raw, donor)
        d_flair, d_img = load(df["flair_baseline"])
        d_seg = np.rint(load(df["seg"])[0]).astype(np.int16)
        d_z, _, _ = cp.zscore(d_flair, d_flair != 0)
        tx = cp.register_affine(flair, img.affine, d_flair, d_img.affine, seed=args.seed)
        d_on_rec = cp.resample_to(d_z, d_img.affine, seg.shape, img.affine, tx)
        comps = cp.resample_to(cp.components(d_seg == 1).astype(np.float32), d_img.affine,
                               seg.shape, img.affine, tx, nearest=True).astype(np.int32)
        blocked = forbidden | (binary_dilation(pasted > 0, cp.STRUCT_26, iterations=2))
        image, new, recs = cp.paste_from_donor(
            image, brain, blocked, csf, d_on_rec, comps, spacing, donor,
            n_wanted=args.n_lesions - len(records), rng=rng, min_mm3=args.min_mm3,
            max_mm3=args.max_mm3, margin_range_mm=tuple(args.margin_mm),
            max_csf_fraction=args.max_csf_fraction, min_contrast=args.min_contrast,
            start_index=len(records) + 1)
        pasted = np.where(new > 0, new, pasted)
        records += recs
        donors_used.append({"pair": donor, "lesions_pasted": len(recs),
                            "seconds": round(time.time() - t0, 1)})
        print(f"donor {donor}: {len(recs)} lesions pasted ({time.time() - t0:.0f} s)")

    synth = np.where(brain, image * std + mean, 0.0).astype(np.float32)
    dst = args.out / args.recipient
    dst.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(synth, img.affine, img.header), dst / "flair_synth.nii.gz")
    for name, arr, dtype in (("pasted_lesions", pasted, np.int16),
                             ("all_lesions", own | (pasted > 0), np.uint8)):
        hdr = img.header.copy()
        hdr.set_data_dtype(dtype)
        nib.save(nib.Nifti1Image(arr.astype(dtype), img.affine, hdr), dst / f"{name}.nii.gz")
    meta = {"recipient": args.recipient, "seed": args.seed,
            "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "donors": donors_used, "lesions": [r.to_dict() for r in records]}
    (dst / "copy_paste.json").write_text(json.dumps(meta, indent=2))

    vol = sum(r.volume_mm3 for r in records)
    print(f"{len(records)} lesions pasted, {vol:.0f} mm3, into {args.recipient}; saved to {dst}")
    fig_path = args.figure or Path("figures") / f"copy_paste_{args.recipient}.png"
    if records:
        figure(flair, synth, pasted, own, img.affine,
               f"Copy-paste into ImaginEM {args.recipient} (baseline FLAIR): {len(records)} "
               f"lesions, {vol:.0f} mm³, from {len(donors_used)} donors", fig_path)
        print(f"figure: {fig_path}")


if __name__ == "__main__":
    main()
