"""Simulate synthetic follow-ups with known per-lesion change from real ImaginEM baselines.

For each pair, the baseline lesions (label 1) are evolved over --steps time points
(`synthsel.dynamics.evolution`), and each step is rendered into the image either with the
heuristic baseline or with the trained diffusion model (or both, from the same masks, so the
two renderers are compared on identical changes).

    # heuristic only (no GPU needed)
    uv run python -I scripts/simulate_followup.py --pairs test --render heuristic --limit 5
    # both renderers, on GPU
    uv run --extra dl python -I scripts/simulate_followup.py --pairs test \
        --render heuristic diffusion --checkpoint runs/inpaint3d/last.pt

Writes to <out>/<pair>/:
    t0_flair.nii.gz, t0_t1.nii.gz             the real baseline (copied, original scale)
    t<k>_<renderer>_{flair,t1}.nii.gz         synthetic time point k
    t<k>_labels.nii.gz                        lesion map with persistent ids at time point k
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
from synthsel.dynamics.evolution import EvolutionConfig, components, evolve_sequence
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
                    choices=["heuristic", "diffusion"])
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--flair-only", action="store_true", help="diffusion sees FLAIR only")
    ap.add_argument("--p-grow", type=float, default=0.25)
    ap.add_argument("--grow-mm", type=float, nargs=2, default=(0.5, 2.0))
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

    cfg = EvolutionConfig(p_grow=args.p_grow, grow_mm=tuple(args.grow_mm))
    for n, name in enumerate(pairs):
        t0 = time.time()
        pair = load_cached(args.cache, name, mmap=False)
        rng = np.random.default_rng((args.seed, n))
        image = pair.image[:2].astype(np.float32)  # baseline FLAIR, T1
        brain = image[0] != 0
        base = components(pair.lesions("baseline"))
        allowed = brain & ~csf_mask(image[1], brain) & ~(pair.seg > 1)  # no real new lesions
        steps = evolve_sequence(base, allowed, pair.spacing, args.steps, rng, cfg)

        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        for c, ch in enumerate(CH):
            save(image[c], pair.meta, out / f"t0_{ch.split('_')[0]}.nii.gz", ch)
        save(base.astype(np.int16), pair.meta, out / "t0_labels.nii.gz")
        contrast = estimate_contrast(image, base > 0, brain) if base.any() else None
        for renderer in args.render:
            current, before = image, base
            for k, st in enumerate(steps, 1):
                if renderer == "heuristic":
                    current = render_step(current, before, st, brain, rng,
                                          **({"contrast": contrast} if contrast else {}))
                else:
                    current = render_step_diffusion(model, current, st, brain, size,
                                                    steps=args.ddim_steps, device=device,
                                                    seed=args.seed + k,
                                                    available=(True, not args.flair_only))
                before = st.labels
                for c, ch in enumerate(CH):
                    save(current[c], pair.meta,
                         out / f"t{k}_{renderer}_{ch.split('_')[0]}.nii.gz", ch)
        for k, st in enumerate(steps, 1):
            save(st.labels.astype(np.int16), pair.meta, out / f"t{k}_labels.nii.gz")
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
