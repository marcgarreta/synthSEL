"""Lesion filling against a lesion-free reference: FSL, NiftySeg, FastSurfer-LIT and synthSEL.

Every method fills the same voxels of the same image with lesions, and its output inside those
voxels is compared with the lesion-free reference of the same brain (the design of MSRepaint's
lesion-filling test, Zhang J. et al., 2025, Fig. 4). Three test sets:

    imaginem   real new lesions (label 2) of ImaginEM test pairs: the follow-up is the image with
               lesions, the baseline (same patient, same grid) the reference. Fill mask: the new
               lesions as annotated (--margin 0, as MSRepaint, FSL and LIT fill the lesion mask
               itself), without voxels that are lesion at baseline. The two
               sessions differ also where nothing changed (noise, registration, intensity), so a
               perfect filler cannot reach zero error; the "floor" row is that difference,
               follow-up against baseline in unchanged tissue 2-4 voxels around the fill mask.
    brainweb   BrainWeb MS phantom with three lesion contrasts and its lesion-free phantom, T1
               only (`prepare_filling_sets.py brainweb`).
    lemon      LEMON healthy brains with transplanted, painted lesions; FLAIR and T1
               (`prepare_filling_sets.py lemon`).
    msseg2     MSSEG-2 (another centre, FLAIR only): the new lesions of the consensus label are
               filled in time 2 and compared with time 1, as for ImaginEM (the cases of
               `make_newlesion_cases.py msseg2`: both times co-registered, z-scored in the
               brain, 1 mm). Only FLAIR, so FSL and FastSurfer-LIT (T1 only) do not apply; the
               "floor" row is computed as for ImaginEM.
    isbi, mslesseg
               the same design on public longitudinal sets with FLAIR and T1, already registered
               to MNI 1 mm by their providers: consecutive visits (k-1, k) of one patient, ISBI
               2015 training (rater-1 masks) and the MSLesSeg patients with 2-4 visits. Each
               visit is annotated separately, so "new" voxels also contain border noise; only
               new lesions are filled: connected components of the visit-k mask (26-connected,
               >= 3 voxels) that do not touch the visit-(k-1) mask dilated by one voxel. Each
               visit is z-scored inside the common brain (lesions excluded from the statistics).
               --cases is the raw root (ISBI: `training/`, MSLesSeg: the folder with `train/`).

Methods (`--methods`):
    unfilled     the image with lesions itself (the error of not filling)
    fsl          FSL lesion_filling (Battaglini et al., 2012), T1 only
    niftyseg     NiftySeg seg_FillLesions (Prados et al., 2016), every available contrast
    lit          FastSurfer-LIT (Pollak et al., 2025), T1 only, GPU (slurm/19_filling.sbatch)
    synthsel     the 3D inpainting model, every available contrast as input (lesion mask empty)
    synthsel_t1  the same model given only T1 (contrast-dropout mode), for a like-for-like
                 comparison with the T1-only tools
    synthsel_mean, synthsel_t1_mean
                 the mean of --samples samples (seeds seed, seed+1, ...; sample 0 is the one
                 of synthsel): an estimate of the posterior mean, which is what RMSE rewards,
                 whereas one sample keeps a realistic texture. Run time = all samples.
    floor        imaginem only: session-to-session difference (see above)

Metrics per contrast inside the fill mask (z-score units of the reference): RMSE, MAE, PSNR
(range: 0.5-99.5th percentile of the reference brain) and mean SSIM (3D Gaussian window), plus
MSRepaint's normalised RMSE: RMSE in raw intensity divided by the mean raw intensity of the
reference NAWM 1-3 voxels around the fill mask. Run time per case.

Methods can be run separately (e.g. LIT on a GPU node) into the same --out folder:

    uv run --extra dl python -I scripts/evaluation/evaluate_filling.py imaginem \
        --cache data/interim/imaginem_cache --checkpoint runs/inpaint3d/step_120000.pt \
        --methods unfilled floor fsl niftyseg synthsel synthsel_t1 --limit 30 \
        --out results/filling/imaginem
    uv run --extra dl python -I scripts/evaluation/evaluate_filling.py brainweb \
        --cases data/interim/filling/brainweb --checkpoint ... --out results/filling/brainweb
    uv run --extra dl python -I scripts/evaluation/evaluate_filling.py lemon \
        --cases data/interim/filling/lemon --checkpoint ... --out results/filling/lemon

Writes <out>/<method>/per_case.csv and <out>/<method>/slices.npz (the axial slice with the most
fill voxels of every case, both contrasts), and <out>/inputs/slices.npz (image with lesions,
reference, fill mask) and <out>/cases.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from synthsel.data.imaginem import load_cached
from synthsel.dynamics.render import ring
from synthsel.evaluation.longitudinal import ssim3d
from synthsel.synthesis.copy_paste import STRUCT_26

CONTRASTS = ("flair", "t1")
METHODS = ("unfilled", "floor", "fsl", "niftyseg", "lit", "synthsel", "synthsel_t1",
           "synthsel_mean", "synthsel_t1_mean")
SYNTHSEL = {"synthsel", "synthsel_t1", "synthsel_mean", "synthsel_t1_mean"}


@dataclass
class Case:
    name: str
    image: np.ndarray  # (2, X, Y, Z) float32, FLAIR and T1, z-scored; zeros if missing
    reference: np.ndarray  # same, lesion-free
    fill: np.ndarray  # bool
    brain: np.ndarray  # bool
    other: np.ndarray  # bool: lesions outside the fill mask (excluded from donors and NAWM)
    spacing: tuple[float, ...]
    available: tuple[bool, bool]
    raw: list  # per contrast {"mean", "std"} of the reference z-score, or None


def cases_imaginem(cache: Path, limit: int, seed: int, min_voxels: int, margin: int
                   ) -> Iterator[Case]:
    pairs = json.loads((cache / "splits.json").read_text())["test"]
    eligible = []
    for p in pairs:
        seg = np.load(cache / p / "seg.npy", mmap_mode="r")
        if int((seg == 2).sum()) >= min_voxels:
            eligible.append(p)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.permutation(eligible)[:limit]) if limit else eligible
    for p in chosen:
        pair = load_cached(cache, p, mmap=False)
        img = pair.image.astype(np.float32)
        brain = (img[0] != 0) & (img[2] != 0)
        new, old = pair.seg == 2, pair.seg == 1
        fill = (binary_dilation(new, STRUCT_26, iterations=margin) if margin else new)
        fill = fill & brain & ~old
        z = pair.meta["zscore"]
        yield Case(p, img[[2, 3]] * brain, img[[0, 1]] * brain, fill, brain, old,
                   pair.spacing, (True, True), [z["flair_baseline"], z["t1_baseline"]])


def cases_msseg2(folder: Path, limit: int, min_voxels: int) -> Iterator[Case]:
    dirs = sorted(d for d in folder.iterdir() if (d / "meta.json").exists())
    eligible = [d for d in dirs if int(np.load(d / "label.npy").sum()) >= min_voxels]
    for d in eligible[:limit] if limit else eligible:
        img = np.load(d / "image.npy").astype(np.float32)  # (time 1, time 2), FLAIR
        brain = (img[0] != 0) | (img[1] != 0)
        fill = (np.load(d / "label.npy") > 0) & brain
        zero = np.zeros_like(img[0])
        meta = json.loads((d / "meta.json").read_text())
        yield Case(f"MSSEG2_{d.name}", np.stack([img[1], zero]) * brain,
                   np.stack([img[0], zero]) * brain, fill, brain, np.zeros_like(brain),
                   tuple(meta["spacing"]), (True, False), [None, None])


def longitudinal_pairs(kind: str, root: Path) -> list[tuple[str, dict, dict]]:
    """(name, files of visit k-1, files of visit k); files: flair, t1, mask."""
    pairs = []
    if kind == "isbi":
        for pat in sorted(root.glob("training0*")):
            visits = sorted(pat.glob("preprocessed/*_flair_pp.nii"))
            files = []
            for f in visits:
                stem = f.name.replace("_flair_pp.nii", "")
                files.append({"flair": f, "t1": f.with_name(f"{stem}_mprage_pp.nii"),
                              "mask": pat / "masks" / f"{stem}_mask1.nii", "stem": stem})
            for a, b in zip(files, files[1:], strict=False):
                pairs.append((f"ISBI_{b['stem'].replace('training', '')}", a, b))
    else:  # mslesseg: train/P<n>/T<k>/P<n>_T<k>_{FLAIR,T1,MASK}.nii.gz
        for pat in sorted((root / "train").glob("P*"), key=lambda p: int(p.name[1:])):
            visits = sorted((d for d in pat.glob("T*") if d.is_dir()),
                            key=lambda d: int(d.name[1:]))
            files = [{"flair": v / f"{pat.name}_{v.name}_FLAIR.nii.gz",
                      "t1": v / f"{pat.name}_{v.name}_T1.nii.gz",
                      "mask": v / f"{pat.name}_{v.name}_MASK.nii.gz", "stem": v.name}
                     for v in visits]
            for a, b in zip(files, files[1:], strict=False):
                pairs.append((f"MSL_{pat.name}_{a['stem']}{b['stem']}", a, b))
    return pairs


def cases_longitudinal(kind: str, root: Path, limit: int, min_voxels: int) -> Iterator[Case]:
    import nibabel as nib
    from scipy.ndimage import label

    from synthsel.data.imaginem import zscore

    def vol(p: Path) -> np.ndarray:
        return np.asanyarray(nib.load(p).dataobj).astype(np.float32)

    done = 0
    for name, a, b in longitudinal_pairs(kind, root):
        if limit and done >= limit:
            break
        f0, t0, m0 = vol(a["flair"]), vol(a["t1"]), vol(a["mask"]) > 0
        f1, t1, m1 = vol(b["flair"]), vol(b["t1"]), vol(b["mask"]) > 0
        if not (f0.shape == t0.shape == f1.shape == t1.shape == m0.shape == m1.shape):
            print(f"{name}: visits on different grids, skipped", flush=True)
            continue
        brain = (f0 > 0) & (t0 > 0) & (f1 > 0) & (t1 > 0)
        lab, n = label(m1, structure=STRUCT_26)
        touch = set(np.unique(lab[binary_dilation(m0, STRUCT_26)])) - {0}
        sizes = np.bincount(lab.ravel())
        keep = [i for i in range(1, n + 1) if i not in touch and sizes[i] >= 3]
        fill = np.isin(lab, keep) & brain
        if int(fill.sum()) < min_voxels:
            continue
        stats_mask = brain & ~m0 & ~m1
        ref, img, raw = [], [], []
        for x0, x1 in ((f0, f1), (t0, t1)):
            _, mean0, std0 = zscore(x0, stats_mask)
            _, mean1, std1 = zscore(x1, stats_mask)
            ref.append(np.where(brain, (x0 - mean0) / std0, 0).astype(np.float32))
            img.append(np.where(brain, (x1 - mean1) / std1, 0).astype(np.float32))
            raw.append({"mean": mean0, "std": std0})
        done += 1
        yield Case(name, np.stack(img), np.stack(ref), fill, brain, (m0 | m1) & ~fill,
                   (1.0, 1.0, 1.0), (True, True), raw)


def cases_prepared(folder: Path, limit: int) -> Iterator[Case]:
    dirs = sorted(d for d in folder.iterdir() if (d / "meta.json").exists())
    for d in dirs[:limit] if limit else dirs:
        meta = json.loads((d / "meta.json").read_text())
        brain = np.load(d / "brain.npy") > 0
        yield Case(d.name, np.load(d / "image.npy").astype(np.float32),
                   np.load(d / "reference.npy").astype(np.float32), np.load(d / "fill.npy") > 0,
                   brain, np.zeros_like(brain), tuple(meta["spacing"]),
                   tuple(meta["available"]), meta["raw"])


def metrics(ref: np.ndarray, out: np.ndarray, mask: np.ndarray, nawm: np.ndarray, brain,
            raw: dict | None) -> dict[str, float]:
    r, p = ref.astype(np.float64), out.astype(np.float64)
    vals = r[brain]
    rng = float(np.percentile(vals, 99.5) - np.percentile(vals, 0.5))
    err = r[mask] - p[mask]
    mse = float((err**2).mean())
    res = {"rmse": mse**0.5, "mae": float(np.abs(err).mean()),
           "psnr": float(10 * np.log10(rng**2 / max(mse, 1e-12))),
           "ssim": float(ssim3d(r, p, rng)[mask].mean()), "nrmse": float("nan")}
    if raw is not None and nawm.any():
        nawm_raw = float(r[nawm].mean()) * raw["std"] + raw["mean"]
        res["nrmse"] = mse**0.5 * raw["std"] / nawm_raw
    return res


def axial(vol: np.ndarray, z: int) -> np.ndarray:
    return np.asarray(vol[..., z], np.float16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("set", choices=["imaginem", "brainweb", "lemon", "msseg2", "isbi",
                                    "mslesseg"])
    ap.add_argument("--cache", type=Path, help="imaginem: the ImaginEM cache")
    ap.add_argument("--cases", type=Path,
                    help="brainweb, lemon: prepare_filling_sets.py output; msseg2: "
                         "make_newlesion_cases.py msseg2 output")
    ap.add_argument("--checkpoint", type=Path, help="synthSEL inpainting checkpoint")
    ap.add_argument("--methods", nargs="+", choices=METHODS,
                    default=["unfilled", "fsl", "niftyseg", "synthsel", "synthsel_t1"])
    ap.add_argument("--limit", type=int, default=0, help="number of cases (0 = all)")
    ap.add_argument("--seed", type=int, default=0, help="imaginem: case selection; sampling")
    ap.add_argument("--min-voxels", type=int, default=20,
                    help="imaginem: pairs with at least this many new-lesion voxels")
    ap.add_argument("--margin", type=int, default=0,
                    help="imaginem: voxels added around the new lesions")
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--samples", type=int, default=8, help="samples averaged by *_mean")
    ap.add_argument("--resample", type=int, default=1,
                    help="RePaint resampling: repeat each DDIM step this many times (MSRepaint: 2)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-volumes", type=Path, default=None,
                    help="also save the filled volumes (float16 npz per case and method), for "
                         "the downstream tests of scripts/evaluation/evaluate_filling_downstream.py")
    args = ap.parse_args()

    model = cfg = device = None
    if SYNTHSEL & set(args.methods):
        import torch

        from synthsel.diffusion.inpaint import load_model

        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
        model, cfg = load_model(args.checkpoint, device)
    nifty = None
    if "niftyseg" in args.methods:
        from synthsel.dynamics.published import find_fill_lesions

        nifty = find_fill_lesions()
    if args.set == "imaginem":
        cases = cases_imaginem(args.cache, args.limit, args.seed, args.min_voxels,
                               args.margin)
    elif args.set in ("isbi", "mslesseg"):
        cases = cases_longitudinal(args.set, args.cases, args.limit, args.min_voxels)
    elif args.set == "msseg2":
        cases = cases_msseg2(args.cases, args.limit, args.min_voxels)
    else:
        cases = cases_prepared(args.cases, args.limit)

    rows = {m: [] for m in args.methods}
    slices = {m: {} for m in args.methods}
    inputs, names = {}, []

    def save() -> None:
        """Write everything so far (called after every case, so a stopped job keeps its cases)."""
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "inputs").mkdir(exist_ok=True)
        np.savez_compressed(args.out / "inputs" / "slices.npz", **inputs)
        (args.out / "cases.json").write_text(json.dumps({"set": args.set, "cases": names,
                                                          "seed": args.seed}, indent=1))
        for m in args.methods:
            if not rows[m]:
                continue
            d = args.out / m
            d.mkdir(exist_ok=True)
            with open(d / "per_case.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[m][0]))
                w.writeheader()
                w.writerows(rows[m])
            np.savez_compressed(d / "slices.npz", **slices[m])
    for case in cases:
        names.append(case.name)
        nawm = ring(case.fill, 1, 3) & case.brain & ~case.other
        z = int(case.fill.sum(axis=(0, 1)).argmax())
        inputs[case.name] = np.stack([axial(case.image[c], z) for c in range(2)]
                                     + [axial(case.reference[c], z) for c in range(2)]
                                     + [axial(case.fill, z), axial(case.brain, z)])
        draws: dict[tuple, list[np.ndarray]] = {}  # samples per input contrasts, reused

        def sample(avail: tuple[bool, bool], n: int, case: Case = case,
                   draws: dict = draws) -> list[np.ndarray]:
            from synthsel.diffusion.inpaint import inpaint_regions

            got = draws.setdefault(avail, [])
            while len(got) < n:
                got.append(inpaint_regions(model, case.image, case.fill,
                                           np.zeros_like(case.fill), cfg["patch"],
                                           steps=args.ddim_steps, seed=args.seed + len(got),
                                           device=device, available=avail,
                                           resample=args.resample))
            return got[:n]

        for m in args.methods:
            t0 = time.time()
            out = np.full_like(case.image, np.nan)
            mask = case.fill
            if m == "unfilled":
                out = case.image.copy()
            elif m == "floor":
                if args.set not in ("imaginem", "msseg2", "isbi", "mslesseg"):
                    continue
                mask = ring(case.fill, 2, 4) & case.brain & ~case.other
                out = case.image.copy()
            elif m == "fsl":
                from synthsel.dynamics.external_fillers import fsl_fill

                if case.available[1]:
                    try:
                        out[1] = fsl_fill(case.image[1], case.fill, case.brain, case.spacing)
                    except RuntimeError as err:  # FSL refuses some lesions: case left out
                        print(f"{case.name} fsl failed, case left out: {str(err)[-120:]}",
                              flush=True)
            elif m == "lit":
                from synthsel.dynamics.external_fillers import lit_fill

                if case.available[1]:
                    try:
                        out[1] = lit_fill(case.image[1], case.fill, case.brain, case.spacing)
                    except RuntimeError as err:
                        print(f"{case.name} lit failed, case left out: {str(err)[-120:]}",
                              flush=True)
            elif m == "niftyseg":
                from synthsel.dynamics.published import niftyseg_fill

                av = [c for c in range(2) if case.available[c]]
                search = case.brain & ~case.fill & ~case.other
                out[av] = niftyseg_fill(case.image[av], case.fill, search, case.spacing, nifty)
            elif m in SYNTHSEL:
                t1_only = m.startswith("synthsel_t1")
                avail = (False, True) if t1_only else tuple(case.available)
                if avail[1] or not t1_only:
                    n = args.samples if m.endswith("_mean") else 1
                    out = np.mean(sample(avail, n), axis=0).astype(np.float32)
                    out[[c for c in range(2) if not avail[c]]] = np.nan
            secs = time.time() - t0
            for c, name in enumerate(CONTRASTS):
                if not case.available[c] or np.isnan(out[c][mask]).any():
                    continue
                r = metrics(case.reference[c], out[c], mask, nawm, case.brain, case.raw[c])
                rows[m].append({"case": case.name, "contrast": name,
                                "voxels": int(mask.sum()), **r, "seconds": secs})
            slices[m][case.name] = np.stack([axial(out[c], z) for c in range(2)])
            if args.save_volumes is not None and not np.isnan(out[1]).all():
                vd = args.save_volumes / case.name
                vd.mkdir(parents=True, exist_ok=True)
                if not (vd / "case.npz").exists():
                    np.savez_compressed(vd / "case.npz",
                                        reference=case.reference.astype(np.float16),
                                        fill=case.fill, brain=case.brain, other=case.other,
                                        spacing=np.asarray(case.spacing))
                np.savez_compressed(vd / f"{m}.npz", out=np.nan_to_num(out).astype(np.float16))
            got = {x["contrast"]: x["rmse"] for x in rows[m] if x["case"] == case.name}
            msg = " ".join(f"rmse_{c} {v:.3f}" for c, v in got.items()) or "-"
            print(f"{case.name} {m:12s} {msg} ({secs:.0f}s)", flush=True)
        save()
    print(f"wrote {args.out} ({len(names)} cases)")



if __name__ == "__main__":
    main()
