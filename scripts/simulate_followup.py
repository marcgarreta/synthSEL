"""Simulate synthetic follow-ups with known per-lesion change from real ImaginEM baselines.

For each pair, the baseline lesions (label 1) are evolved over --steps time points
(`synthsel.dynamics.evolution`). New lesions take the shape of real lesions of training-split
donors (`LesionBank`, --no-bank for random blobs). Each step is rendered with one or more
renderers, all on the same masks, so they are compared on identical changes:

    heuristic   training-free intensity rule (lower bound)
    published   CarveMix for new lesions, NiftySeg patch-based filling (Prados et al., 2016)
                for shrinkage, heuristic for growth (no published method edits a rim)
    diffusion   the trained 3D inpainting model

    # no GPU needed
    uv run python -I scripts/simulate_followup.py --pairs test --render heuristic published
    # partial-volume growth of 2-20 % of the baseline volume per step (sub-voxel SEL-like)
    uv run python -I scripts/simulate_followup.py --pairs test --growth pv --grow-pct 2 20
    # all three, on GPU
    uv run --extra dl python -I scripts/simulate_followup.py --pairs test \
        --render heuristic published diffusion --checkpoint runs/inpaint3d/last.pt

Writes to <out>/<pair>/:
    t0_flair.nii.gz, t0_t1.nii.gz             the real baseline (copied, original scale)
    t<k>_<renderer>_{flair,t1}.nii.gz         synthetic time point k
    t<k>_labels.nii.gz                        lesion map with persistent ids at time point k
    t<k>_growth_fraction.nii.gz               --growth pv: coverage (0..1) of the grown rims
    t0_labels.nii.gz
    changes.json                              every lesion's known change per step
"""

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from synthsel.data.imaginem import denormalise, load_cached, uncrop
from synthsel.dynamics.bank import LesionBank
from synthsel.dynamics.evolution import (EvolutionConfig, EvolutionStep, components,
                                         evolve_sequence)
from synthsel.dynamics.published import find_fill_lesions, render_step_published
from synthsel.dynamics.render import estimate_contrast, render_step
from synthsel.synthesis.copy_paste import csf_mask

CH = ("flair_baseline", "t1_baseline")


def save(volume: np.ndarray, meta: dict, path: Path, channel: str | None = None) -> None:
    vol = denormalise(volume, meta, channel) if channel else volume
    nib.save(nib.Nifti1Image(uncrop(vol, meta), np.asarray(meta["affine"])), path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--pairs", default="test", help="split name, or comma-separated pairs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3, help="follow-ups (>= 3 for true SELs)")
    ap.add_argument("--render", nargs="+", default=["heuristic"],
                    choices=["heuristic", "published", "diffusion"])
    ap.add_argument("--no-bank", action="store_true", help="random blobs for new lesions")
    ap.add_argument("--bank-size", type=int, default=2000)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--flair-only", action="store_true", help="diffusion sees FLAIR only")
    ap.add_argument("--p-grow", type=float, default=0.25)
    ap.add_argument("--grow-mm", type=float, nargs=2, default=(0.5, 2.0),
                    help="binary growth: border displacement per step (mm)")
    ap.add_argument("--growth", choices=["binary", "pv"], default="binary",
                    help="pv: partial-volume growth from the baseline border, in %% of volume")
    ap.add_argument("--grow-pct", type=float, nargs=2, default=(2.0, 20.0),
                    help="pv growth: volume increase per step (%%), compounded")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic/followup"))
    args = ap.parse_args()

    if args.pairs in ("train", "val", "test"):
        pairs = json.loads((args.cache / "splits.json").read_text())[args.pairs]
    else:
        pairs = args.pairs.split(",")
    if args.limit:
        pairs = pairs[: args.limit]

    model, size, device = None, None, "cpu"
    if "diffusion" in args.render:
        import torch

        from synthsel.diffusion.inpaint import load_model, render_step_diffusion

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, mcfg = load_model(args.checkpoint, device)
        size = mcfg["patch"]

    exe = find_fill_lesions() if "published" in args.render else None
    shape_source = None
    if not args.no_bank:  # real lesion shapes from training-split donors (never test patients)
        donors = json.loads((args.cache / "splits.json").read_text())["train"]
        bank = LesionBank(str(args.cache), donors, max_lesions=args.bank_size, seed=args.seed)
        shape_source = bank.sample
        print(f"lesion bank: {len(bank)} real lesions from {len(donors)} donor pairs")
    cfg = EvolutionConfig(p_grow=args.p_grow, grow_mm=tuple(args.grow_mm), growth=args.growth,
                          grow_pct=(args.grow_pct[0] / 100, args.grow_pct[1] / 100))
    for n, name in enumerate(pairs):
        t0 = time.time()
        pair = load_cached(args.cache, name, mmap=False)
        rng = np.random.default_rng((args.seed, n))
        image = pair.image[:2].astype(np.float32)  # baseline FLAIR, T1
        brain = image[0] != 0
        base = components(pair.lesions("baseline"))
        allowed = brain & ~csf_mask(image[1], brain) & ~(pair.seg > 1)  # no real new lesions
        steps = evolve_sequence(base, allowed, pair.spacing, args.steps, rng, cfg,
                                shape_source)

        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        for c, ch in enumerate(CH):
            save(image[c], pair.meta, out / f"t0_{ch.split('_')[0]}.nii.gz", ch)
        save(base.astype(np.int16), pair.meta, out / "t0_labels.nii.gz")
        contrast = estimate_contrast(image, base > 0, brain) if base.any() else None
        hkw = {"contrast": contrast} if contrast else {}
        # pv growth: each renderer paints the whole final rim as lesion once, and every time
        # point blends it in by its coverage fraction (consistent texture, monotonic growth)
        rim = steps[-1].fraction > 0 if steps and steps[-1].fraction is not None else None
        if rim is not None:
            full_labels = base.copy()
            full_labels[rim] = steps[-1].owner[rim]
            full_step = EvolutionStep(full_labels, rim, np.zeros_like(rim))
        for renderer in args.render:
            rrng = np.random.default_rng((args.seed, n, 1))  # same noise for every renderer
            full = None
            if rim is not None and rim.any():
                if renderer == "diffusion":
                    full = render_step_diffusion(model, image, full_step, brain, size,
                                                 steps=args.ddim_steps, device=device,
                                                 seed=args.seed,
                                                 available=(True, not args.flair_only))
                else:  # heuristic; published growth also falls back to it
                    full = render_step(image, base, full_step, brain,
                                       np.random.default_rng((args.seed, n, 2)), **hkw)
            current, before = image, base
            for k, st in enumerate(steps, 1):
                if renderer == "heuristic":
                    current = render_step(current, before, st, brain, rrng, **hkw)
                elif renderer == "published":
                    current = render_step_published(current, before, st, brain, pair.spacing,
                                                    rrng, exe, **hkw)
                else:
                    current = render_step_diffusion(model, current, st, brain, size,
                                                    steps=args.ddim_steps, device=device,
                                                    seed=args.seed + k,
                                                    available=(True, not args.flair_only))
                before = st.labels
                shown = current
                if full is not None:
                    f = st.fraction
                    r = f > 0
                    shown = current.copy()
                    shown[:, r] = (1 - f[r]) * current[:, r] + f[r] * full[:, r]
                for c, ch in enumerate(CH):
                    save(shown[c], pair.meta,
                         out / f"t{k}_{renderer}_{ch.split('_')[0]}.nii.gz", ch)
        for k, st in enumerate(steps, 1):
            save(st.labels.astype(np.int16), pair.meta, out / f"t{k}_labels.nii.gz")
            if st.fraction is not None:
                save(st.fraction.astype(np.float32), pair.meta,
                     out / f"t{k}_growth_fraction.nii.gz")
        record = {"pair": name, "seed": args.seed, "steps": args.steps,
                  "renderers": args.render, "config": cfg.__dict__,
                  "spacing": pair.spacing,
                  "changes": [c.to_dict() for st in steps for c in st.changes]}
        (out / "changes.json").write_text(json.dumps(record, indent=1, default=list))
        kinds = [c["kind"] for c in record["changes"] if c["step"] == 1]
        print(f"{name}: {kinds.count('grow')} grow, {kinds.count('shrink')} shrink, "
              f"{kinds.count('new')} new, {kinds.count('stable')} stable "
              f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
