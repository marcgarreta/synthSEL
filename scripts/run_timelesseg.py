"""Run TimeLesSeg (Caselles-Ballester et al., 2026) on synthetic and real longitudinal series.

Runs in TimeLesSeg's own environment (not synthSEL's): it only needs the standard library and
the `timelesseg` package. The first time point is segmented cross-sectionally (no prior); every
later one longitudinally, with the previous prediction as the prior mask, as in the paper.

    # synthetic follow-ups written by simulate_followup.py (t0 shared by all renderers)
    $TLS_VENV/bin/python -I scripts/run_timelesseg.py --tls $TLS_REPO --device cuda \
        synthetic --sim $SIM/final120k_pv --render heuristic diffusion --out $OUT/final120k_pv
    # real ImaginEM pairs (baseline -> follow-up)
    $TLS_VENV/bin/python -I scripts/run_timelesseg.py --tls $TLS_REPO --device cuda \
        real --raw data/raw/imaginem_longitudinal --pairs FIS_005_01,... --out $OUT/real

Output: <out>/<pair>/t0/..., <out>/<pair>/<renderer>/t<k>/... (synthetic) or
<out>/<pair>/real/t1/... (real); the file to read is the one ending in `_timelesseg.nii.gz`
(FLAIR only by default, so no ensemble). Finished time points are skipped, so the job resumes.
"""

import argparse
import os
import sys
import time
from pathlib import Path


def find_mask(folder: Path) -> Path | None:
    hits = sorted(folder.glob("*_timelesseg_ensemble.nii.gz")) or sorted(
        folder.glob("*_timelesseg.nii.gz"))
    return hits[0] if hits else None


def segment(main, images: list[Path], out: Path, prior: Path | None, args) -> Path:
    done = find_mask(out)
    if done is not None:
        return done
    argv = ["-i", *map(str, images), "-o", str(out), "--device", args.device]
    if prior is not None:
        argv += ["-m", str(prior)]
    if len(images) > 1:
        argv += ["-w", *map(str, args.weights)]
    main(argv)
    mask = find_mask(out)
    if mask is None:
        raise RuntimeError(f"no TimeLesSeg output in {out}")
    return mask


def main_cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tls", type=Path, required=True, help="TimeLesSeg repository (entrypoint.py)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--contrasts", default="flair",
                    help="comma-separated, from flair,t1 (e.g. flair,t1)")
    ap.add_argument("--weights", default="0.75,0.25",
                    help="comma-separated per-contrast weights when several contrasts are used")
    sub = ap.add_subparsers(dest="source", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("--sim", type=Path, required=True)
    s.add_argument("--render", nargs="+", default=["heuristic", "diffusion"])
    s.add_argument("--steps", type=int, default=3)
    s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("real")
    r.add_argument("--raw", type=Path, required=True)
    r.add_argument("--pairs", required=True, help="comma-separated pair names")
    r.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.contrasts = args.contrasts.split(",")
    args.weights = [float(w) for w in args.weights.split(",")]
    if not set(args.contrasts) <= {"flair", "t1"}:
        ap.error("--contrasts: choose from flair, t1")

    # TimeLesSeg reads config.yaml and its weights relative to the working directory, so run
    # from its repository with every other path made absolute first.
    for name in ("sim", "raw", "out"):
        if getattr(args, name, None) is not None:
            setattr(args, name, getattr(args, name).resolve())
    tls = args.tls.resolve()
    os.chdir(tls)
    sys.path.insert(0, str(tls))
    from entrypoint import main  # TimeLesSeg's CLI as a function: main(argv) -> output path

    t_start = time.time()
    if args.source == "synthetic":
        pairs = sorted(p for p in args.sim.iterdir() if (p / "changes.json").exists())
        for folder in pairs:
            t0 = time.time()
            prior = segment(main, [folder / f"t0_{c}.nii.gz" for c in args.contrasts],
                            args.out / folder.name / "t0", None, args)
            base_prior = prior
            for rend in args.render:
                prior = base_prior
                for k in range(1, args.steps + 1):
                    imgs = [folder / f"t{k}_{rend}_{c}.nii.gz" for c in args.contrasts]
                    if not all(i.exists() for i in imgs):
                        break
                    prior = segment(main, imgs, args.out / folder.name / rend / f"t{k}", prior,
                                    args)
            print(f"{folder.name}: done ({time.time() - t0:.0f} s)", flush=True)
    else:
        for pair in args.pairs.split(","):
            t0 = time.time()
            d = args.raw / pair
            prior = segment(main, [d / f"{pair}_{c}_baseline.nii.gz" for c in args.contrasts],
                            args.out / pair / "t0", None, args)
            segment(main, [d / f"{pair}_{c}_followup.nii.gz" for c in args.contrasts],
                    args.out / pair / "real" / "t1", prior, args)
            print(f"{pair}: done ({time.time() - t0:.0f} s)", flush=True)
    print(f"total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main_cli()
