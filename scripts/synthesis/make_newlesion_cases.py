"""Build new-lesion segmentation cases (FLAIR t0, FLAIR t1, new-lesion label) from one source.

    # real ImaginEM pairs: label 2 = new lesion
    uv run python -I scripts/synthesis/make_newlesion_cases.py real --split train --out data/newlesion/real
    # synthetic follow-ups of the same training baselines, one renderer per folder
    uv run python -I scripts/synthesis/make_newlesion_cases.py synth --render heuristic \
        --split train --out data/newlesion/synth_heuristic
    uv run --extra dl python -I scripts/synthesis/make_newlesion_cases.py synth --render diffusion \
        --checkpoint runs/inpaint3d/step_120000.pt --split train \
        --out data/newlesion/synth_diffusion
    # MSSEG-2 (external test): needs HD-BET brain masks, see slurm/README.md
    uv run python -I scripts/synthesis/make_newlesion_cases.py msseg2 --raw data/raw/msseg2_longitudinal \
        --masks data/interim/msseg2_hdbet --out data/newlesion/msseg2

Synthetic follow-ups: one step of `evolve_sequence` with **new lesions only** (no growth or
shrinkage, whose realistic rate is still open), 1-7 new lesions per pair (real ImaginEM
training pairs: median 3, IQR 1-7) shaped like real training-split lesions (`LesionBank`).
The masks depend only on the pair's position in the split and --seed, so every renderer gets
exactly the same new lesions:

    heuristic   intensity rule (`dynamics.render`)
    carvemix    CarveMix copy-paste of the donor lesion (`dynamics.published.carvemix_new`)
    diffusion   the trained 3D inpainting model (`diffusion.inpaint`)

Only the baseline of each pair is used (never its real follow-up), so synthetic cases carry no
real new lesions. --shard i/k splits the pairs over k jobs.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from synthsel.data.imaginem import load_cached
from synthsel.segmentation.newlesion import write_case


def pairs_of(args) -> list[str]:
    pairs = json.loads((args.cache / "splits.json").read_text())[args.split]
    if args.limit:
        pairs = pairs[: args.limit]
    return pairs


def shard(items: list, spec: str) -> list[tuple[int, object]]:
    """(index in the full list, item) for shard `i/k` (0-based)."""
    i, k = (int(v) for v in spec.split("/"))
    return [(n, it) for n, it in enumerate(items) if n % k == i]


def done(out: Path, name: str) -> bool:
    return (out / name / "meta.json").exists()


def make_real(args) -> None:
    for n, name in shard(pairs_of(args), args.shard):
        if done(args.out, name):
            continue
        pair = load_cached(args.cache, name, mmap=True)
        image = np.asarray(pair.image, np.float32)
        write_case(args.out, name, image[0], image[2], np.asarray(pair.seg) == 2, pair.spacing,
                   "imaginem", {"index": n})
        print(name, flush=True)


def make_synth(args) -> None:
    from synthsel.dynamics.bank import LesionBank
    from synthsel.dynamics.evolution import EvolutionConfig, components, evolve_sequence
    from synthsel.dynamics.published import carvemix_new
    from synthsel.dynamics.render import estimate_contrast, render_step
    from synthsel.synthesis.copy_paste import csf_mask

    model = size = None
    if args.render == "diffusion":
        import torch

        from synthsel.diffusion.inpaint import load_model, render_step_diffusion

        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
        model, mcfg = load_model(args.checkpoint, device)
        size = mcfg["patch"]
        print(f"diffusion on {device}, {args.ddim_steps} DDIM steps", flush=True)

    bank_cache = args.bank_cache or args.cache  # healthy recipients (LEMON) take ImaginEM donors
    donors = json.loads((bank_cache / "splits.json").read_text())["train"]
    bank = LesionBank(str(bank_cache), donors, max_lesions=args.bank_size, seed=args.seed)
    cfg = EvolutionConfig(p_grow=0.0, p_shrink=0.0, n_new=tuple(args.n_new))
    only = set(args.only.read_text().split()) if args.only else None
    for n, name in shard(pairs_of(args), args.shard):
        if done(args.out, name) or (only is not None and name not in only):
            continue
        t0 = time.time()
        pair = load_cached(args.cache, name, mmap=False)
        rng = np.random.default_rng((args.seed, n))
        image = pair.image[:2].astype(np.float32)  # baseline FLAIR, T1
        brain = image[0] != 0
        base = components(pair.lesions("baseline"))
        t1_missing = bool(pair.meta.get("t1_missing"))  # FLAIR-only data: CSF is dark on FLAIR too
        allowed = brain & ~csf_mask(image[0 if t1_missing else 1], brain) & ~(pair.seg > 1)
        step = evolve_sequence(base, allowed, pair.spacing, 1, rng, cfg, bank.sample)[0]
        new_ids = [c.lesion for c in step.changes if c.kind == "new"]
        new = np.isin(step.labels, new_ids)
        rrng = np.random.default_rng((args.seed, n, 1))
        if args.render == "heuristic":
            kw = {"contrast": estimate_contrast(image, base > 0, brain)} if base.any() else {}
            out = render_step(image, base, step, brain, rrng, **kw)
        elif args.render == "carvemix":
            out = image
            for lid in new_ids:  # every new lesion has a bank donor (bank.sample is used)
                sl, item = step.sources[lid]
                out = carvemix_new(out, sl, item, brain, pair.spacing)
            out[:, ~brain] = 0
        else:
            out = render_step_diffusion(model, image, step, brain, size, steps=args.ddim_steps,
                                        device=device, seed=args.seed + n, batch=args.batch,
                                        available=(True, not t1_missing))
        write_case(args.out, name, image[0], out[0], new, pair.spacing,
                   f"synthetic/{args.render}",
                   {"index": n, "seed": args.seed, "n_new": len(new_ids),
                    "new_volume_mm3": [c.volume_after_mm3 for c in step.changes
                                       if c.kind == "new"]})
        print(f"{name}: {len(new_ids)} new lesions, {time.time() - t0:.1f}s", flush=True)


def make_msseg2(args) -> None:
    """MSSEG-2: FLAIR time01/time02 (already co-registered), consensus label, HD-BET masks.

    Resampled to `--voxel` mm isotropic (ImaginEM is ~0.94 mm), z-scored inside the union of
    the two brain masks, cropped to the brain. Metrics are computed on this grid.
    """
    import nibabel as nib
    from scipy.ndimage import zoom

    from synthsel.data.imaginem import brain_bbox, zscore

    patients = sorted(p.name for p in args.raw.iterdir() if (p / "ground_truth.nii.gz").exists())
    for n, pid in shard(patients, args.shard):
        if done(args.out, pid):
            continue
        folder = args.raw / pid
        img0 = nib.as_closest_canonical(nib.load(folder / "flair_time01_on_middle_space.nii.gz"))
        spacing = np.asarray(img0.header.get_zooms()[:3], float)
        factor = spacing / args.voxel

        def load(path: Path, order: int, factor: np.ndarray = factor) -> np.ndarray:
            a = np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj).astype(np.float32)
            return zoom(a, factor, order=order)

        f0 = load(folder / "flair_time01_on_middle_space.nii.gz", 1)
        f1 = load(folder / "flair_time02_on_middle_space.nii.gz", 1)
        gt = load(folder / "ground_truth.nii.gz", 1) > 0.5
        brain = np.zeros(f0.shape, bool)
        for tp in ("time01", "time02"):
            brain |= load(args.masks / f"{pid}_{tp}_bet.nii.gz", 1) > 0.5
        box = brain_bbox(brain)
        z0, _, _ = zscore(f0, brain)
        z1, _, _ = zscore(f1, brain)
        write_case(args.out, pid, z0[box], z1[box], (gt & brain)[box], (args.voxel,) * 3,
                   "msseg2", {"index": n, "gt_outside_brain_voxels": int((gt & ~brain).sum())})
        print(pid, int(gt.sum()), "new-lesion voxels", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=["real", "synth", "msseg2"])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/k: this job does pairs n with n %% k == i")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--render", choices=["heuristic", "carvemix", "diffusion"])
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4, help="diffusion patches at once (1 on a Mac)")
    ap.add_argument("--n-new", type=int, nargs=2, default=(1, 7))
    ap.add_argument("--bank-size", type=int, default=2000)
    ap.add_argument("--bank-cache", type=Path, default=None,
                    help="cache of the lesion donors (train split); default --cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", type=Path, default=None,
                    help="file with one pair name per line: make cases only for these pairs "
                         "(each keeps its index in the full split, so its draws do not change)")
    ap.add_argument("--raw", type=Path, default=Path("data/raw/msseg2_longitudinal"))
    ap.add_argument("--masks", type=Path, default=Path("data/interim/msseg2_hdbet"))
    ap.add_argument("--voxel", type=float, default=1.0)
    args = ap.parse_args()
    if args.source == "synth" and args.render is None:
        ap.error("synth needs --render")
    if args.render == "diffusion" and args.checkpoint is None:
        ap.error("--render diffusion needs --checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    {"real": make_real, "synth": make_synth, "msseg2": make_msseg2}[args.source](args)


if __name__ == "__main__":
    main()
