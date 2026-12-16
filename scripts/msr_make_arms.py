"""MSRepaint-style synthesis comparison, step 2: the synthetic training sets (arms 2-4).

All inputs come from scripts/msr_mni.py (MNI152 1 mm, LST-AI layout); outputs use the same
layout, one folder per synthetic case, so LST-AI's training code reads any arm directly.

    carvemix    arm 2: official CarveMix (synthsel.synthesis.carvemix) on the ISBI sessions,
                --per-space cases per ISBI patient as target (MSRepaint: 200 x 5 = 1,000); the
                donor is any other ISBI session. The carved region and the pair are kept for arm 3.
                --harmonise (arm carvemix_h, our addition): the same plan, regions and labels,
                but every donor contrast is first mapped onto the target's brain mean and SD
                (synthsel.synthesis.carvemix.match_scale), as the raw ISBI sessions differ in
                scale by up to two (FLAIR) and three (T1) orders of magnitude. Run after
                carvemix: it reuses carvemix_plan.json.
    synth_carve arm 3: the same targets, carved regions and labels, but the image is rendered by
                synthSEL instead of pasted: R = carved region, L = CarveMix label inside R
                (MSRepaint's "MSRepaint on ISBI with CarveMix lesion masks"). GPU.
    synth_dict  arm 4: lesion dictionaries (MSRepaint Sec. 2.8). A composite mask = 1/8 of the
                lesions of each of 8 random dictionary scans (ImaginEM and MSLesSeg training
                masks, all in MNI), kept only where it falls inside the brain of a healthy LEMON
                subject and not in CSF; synthSEL paints it (R = mask + 1 voxel, L = mask).
                --per-space cases per LEMON subject. GPU. In native space (msr_mni.py --space
                native) --warped-dictionary gives the dictionary masks already warped into each
                LEMON subject (scripts/msr_warp_dictionary.py), as MSRepaint does.

GPU arms are split with --shard i --shards n so several jobs can run in parallel; finished cases
are skipped, so a stopped job can be resubmitted. For the ISBI scarce-data experiment
(scripts/msr_isbi_folds.py), --same-patient renders only the CarveMix cases whose donor is the
target's own patient, and --skip-shards leaves out the cases of shards that are already running.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, label

from synthsel.data.imaginem import zscore
from synthsel.synthesis.carvemix import carvemix
from synthsel.synthesis.copy_paste import STRUCT_26

CSF_Z, MAX_CSF, MIN_IN_BRAIN = -1.0, 0.25, 0.95  # dictionary lesion placement checks


def load_case(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(2, X, Y, Z) FLAIR and T1, binary label, affine."""
    n = folder.name
    f = nib.load(folder / f"{n}_flair.nii.gz")
    img = np.stack([np.asanyarray(f.dataobj), np.asanyarray(nib.load(
        folder / f"{n}_t1.nii.gz").dataobj)]).astype(np.float32)
    seg = np.asanyarray(nib.load(folder / f"{n}_seg.nii.gz").dataobj) > 0
    return img, seg, f.affine


def save_case(out: Path, name: str, img: np.ndarray, seg: np.ndarray, affine: np.ndarray,
              extra: dict | None = None) -> None:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    for c, key in enumerate(("flair", "t1")):
        nib.save(nib.Nifti1Image(img[c].astype(np.float32), affine), d / f"{name}_{key}.nii.gz")
    nib.save(nib.Nifti1Image(seg.astype(np.uint8), affine), d / f"{name}_seg.nii.gz")
    if extra:
        (d / "meta.json").write_text(json.dumps(extra))


def patient(name: str) -> str:
    return name.rsplit("_", 1)[0]  # ISBI_01_02 -> ISBI_01


# --- arm 2 ---------------------------------------------------------------------------------
def make_carvemix(args: argparse.Namespace) -> None:
    names = json.loads((args.isbi / "scans.json").read_text())
    rng = np.random.default_rng(args.seed)
    out = args.out / ("carvemix_h" if args.harmonise else "carvemix")
    carve = args.out / "carvemix_regions"  # carved region of each case, for arm 3
    carve.mkdir(parents=True, exist_ok=True)
    plan_file = args.out / "carvemix_plan.json"
    if args.harmonise:  # same pairs and seeds as arm carvemix, so the same regions and labels
        if not plan_file.exists():
            raise SystemExit(f"{plan_file} missing: run the carvemix arm first")
        plan = [tuple(p) for p in json.loads(plan_file.read_text())]
    else:
        patients = sorted({patient(n) for n in names})
        plan = []
        for p in patients:  # targets of patient p, donors any other session
            own = [n for n in names if patient(n) == p]
            for i in range(args.per_space):
                a = own[rng.integers(len(own))]
                others = [n for n in names if n != a]
                plan.append((f"CM_{p[5:]}_{i:03d}", a, others[rng.integers(len(others))],
                             int(rng.integers(1 << 31))))
        plan_file.write_text(json.dumps(plan, indent=0))
    cache: dict[str, tuple] = {}
    for name, a, b, seed in plan:
        if (out / name / f"{name}_seg.nii.gz").exists():
            continue
        for k in [k for k in cache if k not in (a, b)][: max(0, len(cache) - 6)]:
            del cache[k]  # evict old scans, never this pair
        for n in (a, b):
            if n not in cache:
                cache[n] = load_case(args.isbi / n)
        (ia, la, aff), (ib, lb, _) = cache[a], cache[b]
        img, lab, mask, lam = carvemix(ia, ib, la, lb, (1.0, 1.0, 1.0),
                                       np.random.default_rng(seed), harmonise=args.harmonise)
        save_case(out, name, img, lab > 0, aff, {"target": a, "donor": b, "lam_mm": lam,
                                                 "harmonised": args.harmonise})
        if args.harmonise:  # the region is the arm carvemix one: check, do not overwrite
            old = np.load(carve / f"{name}.npz")["region"]
            if not np.array_equal(old, np.packbits(mask)):
                raise SystemExit(f"{name}: carved region differs from arm carvemix")
        else:
            np.savez_compressed(carve / f"{name}.npz", region=np.packbits(mask))
        print(f"{name}: target {a}, donor {b}, lam {lam:+.1f} mm, "
              f"{int(mask.sum())} voxels carved", flush=True)


# --- synthSEL rendering --------------------------------------------------------------------
class Renderer:
    def __init__(self, checkpoint: Path, steps: int):
        import torch

        from synthsel.diffusion.inpaint import load_model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.cfg = load_model(checkpoint, self.device)
        self.steps = steps

    def __call__(self, img: np.ndarray, region: np.ndarray, lesion: np.ndarray, seed: int
                 ) -> np.ndarray:
        """Paint `region` of `img` (raw intensities, 0 outside the brain), lesion inside
        `lesion`; z-scored within the brain per contrast, as the model was trained."""
        from synthsel.diffusion.inpaint import inpaint_regions

        brain = img[0] > 0
        z, stats = np.zeros_like(img), []
        for c in range(img.shape[0]):
            own = brain & (img[c] > 0)
            z[c], mean, std = zscore(img[c], own)
            stats.append((mean, std))
        region = region & brain
        out = inpaint_regions(self.model, z, region, lesion & region, self.cfg["patch"],
                              steps=self.steps, seed=seed, device=self.device)
        res = img.copy()
        for c, (mean, std) in enumerate(stats):
            res[c] = np.where(region, np.clip(out[c] * std + mean, 0, None), img[c])
        return res


def shard(items: list, args: argparse.Namespace) -> list:
    return items[args.shard::args.shards]


def make_synth_carve(args: argparse.Namespace) -> None:
    plan = json.loads((args.out / "carvemix_plan.json").read_text())
    # the first --per-space cases of each patient, so a smaller run uses the same CarveMix masks
    plan = [p for p in plan if int(p[0].rsplit("_", 1)[1]) < args.per_space]
    if args.skip_shards:  # cases left to the running jobs of a --skip-of-way split
        plan = [p for i, p in enumerate(plan) if i % args.skip_of not in args.skip_shards]
    if args.same_patient:  # only cases whose donor is another session of the target's patient
        plan = [p for p in plan if patient(p[1]) == patient(p[2])]
    out = args.out / "synth_carve"
    render = Renderer(args.checkpoint, args.ddim_steps)
    for name, a, b, seed in shard(plan, args):
        sname = "SC" + name[2:]
        if (out / sname / f"{sname}_seg.nii.gz").exists():
            continue
        img, _, aff = load_case(args.isbi / a)
        cm = args.out / "carvemix" / name
        lab = np.asanyarray(nib.load(cm / f"{name}_seg.nii.gz").dataobj) > 0
        packed = np.load(args.out / "carvemix_regions" / f"{name}.npz")["region"]
        region = np.unpackbits(packed)[: lab.size].reshape(lab.shape).astype(bool)
        # CarveMix pastes the donor's voxels, so its label may reach past the target's brain;
        # synthSEL paints only inside the target's brain, so the label is cut there
        lab = np.where(region, lab & (img[0] > 0), lab)
        res = render(img, region, lab, seed)
        save_case(out, sname, res, lab, aff, {"target": a, "donor": b, "from": name})
        print(f"{sname}: {int(region.sum())} voxels repainted, {int((lab & region).sum())} "
              f"lesion", flush=True)


def composite_mask(dictionary: list[Path], brain: np.ndarray, flair_z: np.ndarray,
                   rng: np.random.Generator, n_scans: int = 8) -> np.ndarray:
    """MSRepaint Sec. 2.8.2: 1/8 of the lesions of each of 8 random dictionary scans, kept only
    if (almost) all inside the brain and not mostly in CSF of the target."""
    out = np.zeros(brain.shape, bool)
    for i in rng.choice(len(dictionary), size=min(n_scans, len(dictionary)), replace=False):
        d = dictionary[i]
        path = d if d.is_file() else d / f"{d.name}_seg.nii.gz"
        seg = np.asanyarray(nib.load(path).dataobj) > 0
        lab, n = label(seg, structure=STRUCT_26)
        if n == 0:
            continue
        take = rng.choice(np.arange(1, n + 1), size=max(1, round(n / n_scans)), replace=False)
        for lid in take:
            comp = lab == lid
            vox = comp.sum()
            if (comp & brain).sum() < MIN_IN_BRAIN * vox:
                continue
            if ((flair_z < CSF_Z) & comp).sum() > MAX_CSF * vox:
                continue
            out |= comp & brain
    return out


def make_synth_dict(args: argparse.Namespace) -> None:
    bases = json.loads((args.lemon / "scans.json").read_text())[: args.spaces]
    dictionary = []
    for root in args.dictionary or []:
        dictionary += [root / n for n in json.loads((root / "scans.json").read_text())]
    plan = [(f"SD_{b[6:]}_{i:03d}", b, args.seed * 100_000 + j * 1000 + i)
            for j, b in enumerate(bases) for i in range(args.per_space)]
    out = args.out / "synth_dict"
    render = Renderer(args.checkpoint, args.ddim_steps)
    loaded: dict[str, tuple] = {}
    for name, b, seed in shard(plan, args):
        if (out / name / f"{name}_seg.nii.gz").exists():
            continue
        if b not in loaded:
            img, _, aff = load_case(args.lemon / b)
            brain = img[0] > 0
            fz = zscore(img[0], brain)[0]
            loaded = {b: (img, aff, brain, fz)}
            if args.warped_dictionary:  # this subject's own warped copy of the dictionary
                dictionary = sorted((args.warped_dictionary / b).glob("*_seg.nii.gz"))
        img, aff, brain, fz = loaded[b]
        rng = np.random.default_rng(seed)
        mask = np.zeros(brain.shape, bool)
        for _ in range(5):  # a draw can lose every lesion to the checks
            mask = composite_mask(dictionary, brain, fz, rng)
            if mask.any():
                break
        region = binary_dilation(mask, STRUCT_26) & brain
        res = render(img, region, mask, seed)
        save_case(out, name, res, mask, aff, {"base": b})
        print(f"{name}: {int(label(mask, structure=STRUCT_26)[1])} lesions, "
              f"{int(mask.sum())} voxels", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arm", choices=["carvemix", "synth_carve", "synth_dict"])
    ap.add_argument("--isbi", type=Path, help="msr_mni.py output of the isbi set")
    ap.add_argument("--lemon", type=Path, help="msr_mni.py output of the lemon set")
    ap.add_argument("--dictionary", type=Path, nargs="+",
                    help="msr_mni.py sets whose masks form the lesion dictionary")
    ap.add_argument("--warped-dictionary", type=Path,
                    help="synth_dict, native space: msr_warp_dictionary.py output")
    ap.add_argument("--out", type=Path, required=True, help="root of the arms")
    ap.add_argument("--per-space", type=int, default=200, help="cases per anatomical space")
    ap.add_argument("--spaces", type=int, default=5, help="synth_dict: LEMON subjects")
    ap.add_argument("--checkpoint", type=Path, help="synthSEL checkpoint (GPU arms)")
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--harmonise", action="store_true",
                    help="carvemix: map each donor onto the target's intensity scale first "
                         "(arm carvemix_h; reuses carvemix_plan.json)")
    ap.add_argument("--same-patient", action="store_true",
                    help="synth_carve: only cases whose donor is the target's own patient")
    ap.add_argument("--skip-shards", type=int, nargs="*", default=[],
                    help="synth_carve: leave out the cases of these shards of a --skip-of split")
    ap.add_argument("--skip-of", type=int, default=16)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"carvemix": make_carvemix, "synth_carve": make_synth_carve,
     "synth_dict": make_synth_dict}[args.arm](args)


if __name__ == "__main__":
    main()
