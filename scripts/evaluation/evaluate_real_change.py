"""Paired realism: render the *real* change of a pair and compare with its *real* follow-up.

    # ImaginEM test pairs: real new lesions (label 2), in domain (3D FLAIR + T1)
    uv run --extra dl python -I scripts/evaluation/evaluate_real_change.py imaginem \
        --checkpoint runs/inpaint3d/step_120000.pt --out results/real_change/imaginem
    # Open MS longitudinal: real change mask (growth, new, decrease), external, 3 mm slices
    uv run --extra dl python -I scripts/evaluation/evaluate_real_change.py openms \
        --raw data/raw/openms_longitudinal --checkpoint runs/inpaint3d/step_120000.pt \
        --out results/real_change/openms
    # ISBI 2015: new lesions between consecutive time points (both raters agree), external
    uv run --extra dl python -I scripts/evaluation/evaluate_real_change.py isbi \
        --raw data/raw/isbi2015/training --checkpoint runs/inpaint3d/step_120000.pt \
        --out results/real_change/isbi

For each pair the baseline is kept and only the voxels that really changed are repainted, by:

    unchanged   the baseline copied (the error of rendering nothing)
    heuristic   intensity rule (`dynamics.render`)
    diffusion   the trained 3D inpainting model

CarveMix is not included: it pastes a donor lesion with the donor's shape, so it cannot render a
given mask. Every region is then compared with the real follow-up (`evaluation.paired`).

Open MS change regions have no direction label; they are split by the sign of the real FLAIR
difference (follow-up minus baseline, z-scored): increases next to a bright baseline structure
(an approximate baseline lesion, FLAIR z > --bright-z) are "enlarging", other increases "new",
decreases "decrease" (painted as healthy tissue). Images are resampled to --voxel mm isotropic.

ISBI 2015 has no change mask: lesions were delineated separately at each time point, so the
difference of two masks also contains delineation noise. A lesion of time point t+1 is taken as
new only when both raters mark it at t+1 (overlap) and neither rater marks anything within one
voxel of it at t; components below --min-new voxels are ignored. The preprocessed images are
already registered to the 1 mm MNI template, so consecutive time points share one grid.

Writes <out>/per_region.csv, <out>/summary.json and <out>/examples.npz (crops of the first
regions, for figures).
"""

import argparse
import csv
import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from synthsel.dynamics.evolution import EvolutionStep, LesionChange, components
from synthsel.dynamics.render import DEFAULT_CONTRAST, estimate_contrast, render_step
from synthsel.evaluation.paired import paired_metrics
from synthsel.synthesis.copy_paste import STRUCT_26

CHANNELS = ("flair", "t1")


def imaginem_pairs(args) -> Iterator[dict]:
    from synthsel.data.imaginem import load_cached

    pairs = json.loads((args.cache / "splits.json").read_text())[args.split]
    for name in pairs[: args.limit or None]:
        p = load_cached(args.cache, name, mmap=False)
        img = p.image.astype(np.float32)
        seg = p.seg
        base_lab = components(seg == 1)
        new_lab = components(seg == 2)
        if new_lab.max() == 0:
            continue
        after = base_lab.copy()
        changes, kinds = [], {}
        for k in range(1, new_lab.max() + 1):
            lid = int(base_lab.max()) + k
            after[new_lab == k] = lid
            changes.append(LesionChange(lid, 1, "new", 0.0, 0.0))
            kinds[lid] = "new"
        step = EvolutionStep(after, new_lab > 0, np.zeros_like(seg, bool), changes)
        yield {"name": name, "base": img[:2], "real": img[2:], "before": base_lab, "step": step,
               "kinds": kinds, "spacing": p.spacing, "lesions_base": seg == 1}


def openms_pairs(args) -> Iterator[dict]:
    import nibabel as nib
    from scipy.ndimage import zoom

    from synthsel.data.imaginem import brain_bbox, zscore

    patients = sorted((p for p in args.raw.iterdir()
                       if p.is_dir() and p.name.startswith("patient")),
                      key=lambda p: int(p.name[7:]))
    for folder in patients[: args.limit or None]:
        pid = folder.name
        ref = nib.as_closest_canonical(nib.load(folder / f"{pid}_brainmask.nii.gz"))
        factor = np.asarray(ref.header.get_zooms()[:3], float) / args.voxel

        def load(name, order, factor=factor, folder=folder, pid=pid):
            a = nib.as_closest_canonical(nib.load(folder / f"{pid}_{name}.nii.gz"))
            return zoom(np.asanyarray(a.dataobj).astype(np.float32), factor, order=order)

        brain = load("brainmask", 1) > 0.5
        gt = (load("gt", 1) > 0.5) & brain
        vols = {}
        for s in (1, 2):
            for c, mod in (("flair", "FLAIR"), ("t1", "T1W")):
                z, _, _ = zscore(load(f"study{s}_{mod}reg", 1), brain)
                vols[(s, c)] = z
        box = brain_bbox(brain)
        base = np.stack([vols[(1, c)][box] for c in CHANNELS])
        real = np.stack([vols[(2, c)][box] for c in CHANNELS])
        brain, gt = brain[box], gt[box]
        base[:, ~brain] = 0
        real[:, ~brain] = 0
        bright = components(brain & (base[0] > args.bright_z))
        sizes = np.bincount(bright.ravel())
        bright = np.where(sizes[bright] >= 10, bright, 0) * (bright > 0)
        before = components(bright > 0)
        diff = real[0] - base[0]
        change = components(gt)
        after = before.copy()
        to_lesion = np.zeros_like(gt)
        to_healthy = np.zeros_like(gt)
        changes, kinds = [], {}
        next_id = int(before.max()) + 1
        near = binary_dilation(before > 0, STRUCT_26)
        for k in range(1, change.max() + 1):
            reg = change == k
            if np.median(diff[reg]) < 0:
                to_healthy |= reg
                after[reg] = 0
                continue
            touching = np.unique(before[binary_dilation(reg, STRUCT_26) & (before > 0)])
            if (reg & near).any() and len(touching):
                lid, kind = int(touching[0]), "enlarging"
            else:
                lid, kind = next_id, "new"
                next_id += 1
                changes.append(LesionChange(lid, 1, "new", 0.0, 0.0))
            after[reg] = lid
            to_lesion |= reg
            kinds[k] = kind
        step = EvolutionStep(after, to_lesion, to_healthy, changes)
        yield {"name": pid, "base": base, "real": real, "before": before, "step": step,
               "kinds": kinds, "spacing": (args.voxel,) * 3, "lesions_base": before > 0,
               "change": change, "brain": brain}


def isbi_pairs(args) -> Iterator[dict]:
    import nibabel as nib

    from synthsel.data.imaginem import brain_bbox, zscore

    def load(path: Path) -> np.ndarray:
        return np.asanyarray(nib.load(path).dataobj).astype(np.float32)

    for pdir in sorted(args.raw.glob("training0*"))[: args.limit or None]:
        stems = sorted(f.name.replace("_flair_pp.nii", "")
                       for f in (pdir / "preprocessed").glob("*_flair_pp.nii"))
        for s0, s1 in zip(stems[:-1], stems[1:], strict=True):
            img = {s: [load(pdir / "preprocessed" / f"{s}_{m}_pp.nii") for m in ("flair", "mprage")]
                   for s in (s0, s1)}
            masks = {(s, r): load(pdir / "masks" / f"{s}_mask{r}.nii") > 0.5
                     for s in (s0, s1) for r in (1, 2)}
            brain = (img[s0][0] != 0) & (img[s1][0] != 0)
            box = brain_bbox(brain)
            vol = {s: np.stack([zscore(v, brain)[0][box] for v in img[s]]) for s in (s0, s1)}
            brain = brain[box]
            m = {k: v[box] & brain for k, v in masks.items()}
            before_any = binary_dilation(m[(s0, 1)] | m[(s0, 2)], STRUCT_26)
            cand = components(m[(s1, 1)])
            before = components(m[(s0, 1)])
            after = before.copy()
            changes, kinds, new = [], {}, np.zeros_like(brain)
            next_id = int(before.max()) + 1
            for k in range(1, cand.max() + 1):
                reg = cand == k
                agreed = (reg & m[(s1, 2)]).any()  # rater 2 marks it too
                if reg.sum() < args.min_new or (reg & before_any).any() or not agreed:
                    continue
                after[reg] = next_id
                changes.append(LesionChange(next_id, 1, "new", 0.0, 0.0))
                kinds[next_id] = "new"
                new |= reg
                next_id += 1
            if not kinds:
                continue
            step = EvolutionStep(after, new, np.zeros_like(new), changes)
            yield {"name": f"{s0}_{s1[-2:]}", "base": vol[s0], "real": vol[s1], "before": before,
                   "step": step, "kinds": kinds, "spacing": (1.0, 1.0, 1.0),
                   "lesions_base": before > 0, "brain": brain}


def regions_of(pair: dict) -> list[tuple[str, np.ndarray]]:
    """(kind, mask) for every changed region of a pair."""
    if "change" in pair:  # Open MS: components of the change mask, kind from the split
        out = []
        for k in range(1, pair["change"].max() + 1):
            reg = pair["change"] == k
            out.append((pair["kinds"].get(k, "decrease"), reg))
        return out
    step = pair["step"]
    return [("new", step.labels == lid) for lid in pair["kinds"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=["imaginem", "openms", "isbi"])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--raw", type=Path, default=Path("data/raw/openms_longitudinal"))
    ap.add_argument("--voxel", type=float, default=1.0)
    ap.add_argument("--bright-z", type=float, default=2.0)
    ap.add_argument("--min-new", type=int, default=10, help="ISBI: smallest new lesion (voxels)")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch

    from synthsel.diffusion.inpaint import load_model, render_step_diffusion

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, mcfg = load_model(args.checkpoint, device)
    args.out.mkdir(parents=True, exist_ok=True)
    sources = {"imaginem": imaginem_pairs, "openms": openms_pairs, "isbi": isbi_pairs}
    pairs = sources[args.source](args)
    rows, examples = [], []
    for n, pair in enumerate(pairs):
        t0 = time.time()
        base, real, step = pair["base"], pair["real"], pair["step"]
        brain = pair.get("brain", base[0] != 0)
        valid = brain & (real[0] != 0)
        les = pair["lesions_base"]
        contrast = (estimate_contrast(base, les, brain) if les.sum() >= 20 else DEFAULT_CONTRAST)
        rng = np.random.default_rng((args.seed, n))
        renders = {
            "unchanged": base,
            "heuristic": render_step(base, pair["before"], step, brain, rng, contrast=contrast),
            "diffusion": render_step_diffusion(model, base, step, brain, mcfg["patch"],
                                               steps=args.ddim_steps, device=device,
                                               seed=args.seed + n, batch=args.batch,
                                               available=(True, True)),
        }
        changed_any = step.to_lesion | step.to_healthy
        exclude = binary_dilation(les | changed_any | (real[0] > 3.0), STRUCT_26)
        for r, (kind, reg) in enumerate(regions_of(pair)):
            reg = reg & valid
            if reg.sum() < 3:
                continue
            for renderer, img in renders.items():
                for c, ch in enumerate(CHANNELS):
                    m = paired_metrics(img[c], real[c], base[c], reg, valid, exclude & ~reg)
                    rows.append({"pair": pair["name"], "region": r, "kind": kind,
                                 "renderer": renderer, "channel": ch, **m})
            if len(examples) < args.examples:
                cen = np.round(np.argwhere(reg).mean(0)).astype(int)
                from synthsel.diffusion.patches import crop

                examples.append(np.stack([crop(v, cen, 48) for v in (
                    base[0], real[0], renders["heuristic"][0], renders["diffusion"][0],
                    reg.astype(np.float32))]))
        print(f"{pair['name']}: {len(regions_of(pair))} regions, {time.time() - t0:.0f}s",
              flush=True)

    with open(args.out / "per_region.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if examples:
        np.savez_compressed(args.out / "examples.npz", crops=np.stack(examples).astype(np.float16))
    summary = summarise(rows)
    summary["args"] = {k: str(v) for k, v in vars(args).items()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def summarise(rows: list[dict]) -> dict:
    """Median (IQR) per kind / channel / renderer, and paired Wilcoxon diffusion vs heuristic."""
    from scipy.stats import wilcoxon

    out: dict = {}
    keys = sorted({(r["kind"], r["channel"]) for r in rows})
    for kind, ch in [*keys, *[("all", c) for c in CHANNELS]]:
        sel = [r for r in rows if (kind == "all" or r["kind"] == kind) and r["channel"] == ch]
        block: dict = {"regions": len({(r["pair"], r["region"]) for r in sel})}
        by = {}
        for ren in ("unchanged", "heuristic", "diffusion"):
            rr = sorted((r for r in sel if r["renderer"] == ren),
                        key=lambda r: (r["pair"], r["region"]))
            by[ren] = rr
            if not rr:
                continue
            mae = np.array([r["mae"] for r in rr])
            cerr = np.abs([r["contrast_error"] for r in rr])
            block[ren] = {"mae_median": float(np.median(mae)),
                          "mae_iqr": [float(np.percentile(mae, 25)),
                                      float(np.percentile(mae, 75))],
                          "abs_contrast_error_median": float(np.median(cerr)),
                          "contrast_synth_median": float(np.median(
                              [r["contrast_synth"] for r in rr]))}
        if by.get("diffusion") and by.get("heuristic"):
            rr = by["diffusion"]
            block["contrast_real_median"] = float(np.median([r["contrast_real"] for r in rr]))
            block["mae_floor_median"] = float(np.nanmedian([r["mae_floor"] for r in rr]))
            for metric in ("mae", "contrast_error"):
                a = np.abs([r[metric] for r in by["diffusion"]])
                b = np.abs([r[metric] for r in by["heuristic"]])
                if len(a) >= 10 and np.any(a != b):
                    p = float(wilcoxon(a, b).pvalue)
                    block[f"wilcoxon_{metric}_diffusion_vs_heuristic_p"] = p
                    block[f"{metric}_diffusion_better_share"] = float(np.mean(a < b))
        out[f"{kind}/{ch}"] = block
    return out


if __name__ == "__main__":
    main()
