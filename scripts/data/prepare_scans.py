"""Cache single-scan MS datasets in the ImaginEM pair format, for training and testing the
inpainting model on other sites.

Each scan becomes a pseudo-pair whose baseline and follow-up are the same scan (channels FLAIR,
T1, FLAIR, T1, as `imaginem.CHANNELS`), with every lesion as label 1. The patch sampler and
evaluate_inpainting.py then read it like an ImaginEM pair: lesion, rim and healthy regions are
drawn from the scan's own lesions. Z-score inside the brain and crop to the brain, as for
ImaginEM. Only scans with FLAIR, T1 and a lesion mask are kept.

    mslesseg      MSLesSeg (Guarnera et al., 2025; CC BY): 1 mm MNI, skull-stripped. train/ ->
                  split "train" (53 patients, 1-4 time points), test/ -> split "test" (22).
    openms_cross  Open MS cross-sectional (Lesjak et al., 2018): coregistered_resampled/, 1 mm,
                  brain mask applied here, consensus lesion mask. All 30 -> split "test".
    isbi          ISBI 2015 training set (Carass et al., 2017): preprocessed/ (1 mm MNI,
                  skull-stripped) FLAIR and MPRAGE, mask of rater --rater. Every time point is
                  one scan (21) -> split "test". Test only (licence: challenge use).
    lemon         LEMON healthy adults (Babayan et al., 2019): raw 3D FLAIR, brain mask from
                  HD-BET (--masks), resampled to --voxel mm. No lesions and no T1 on the FLAIR
                  grid: T1 channels are zero ("t1_missing"), so models run in FLAIR-only mode.
                  The selected subjects (--subjects) -> split "test", or --split train for
                  healthy training data (synthSEL v2), with --exclude <file> (ids, one per line,
                  e.g. the lesion-filling test subjects) left out.

    uv run python -I scripts/data/prepare_scans.py mslesseg \
        --raw "$LUSTRE/mslesseg/raw/MSLesSeg Dataset" --cache $LUSTRE/mslesseg_cache
    uv run python -I scripts/data/prepare_scans.py openms_cross --cache data/interim/openms_cache \
        --raw data/raw/openms_cross_sectional/coregistered_resampled
    uv run python -I scripts/data/prepare_scans.py isbi --raw data/raw/isbi2015/training \
        --cache data/interim/isbi_cache
    uv run python -I scripts/data/prepare_scans.py lemon --raw data/raw/lemon/MRI_Raw \
        --masks data/interim/lemon_hdbet --voxel 1.0 --cache data/interim/lemon_cache \
        --subjects data/raw/lemon/selected_young_highres_flair.txt
    # combined training cache: ImaginEM + MSLesSeg train (symlinks), ImaginEM val and test
    uv run python -I scripts/data/prepare_scans.py combine --cache $LUSTRE/combined_cache \
        --parts $LUSTRE/imaginem_cache $LUSTRE/mslesseg_cache
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from synthsel.data.imaginem import CHANNELS, brain_bbox, lesion_index, zscore

ORIENTATION = ("L", "A", "S")  # axis codes of the ImaginEM volumes, cached as delivered


def resample(vol: np.ndarray, affine: np.ndarray, spacing: tuple[float, ...], voxel: float,
             order: int) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """Resample to isotropic `voxel` mm, keeping the corner of the first voxel in place."""
    from scipy.ndimage import zoom

    factor = np.asarray(spacing, float) / voxel
    out = zoom(vol, factor, order=order, grid_mode=True, mode="grid-constant")
    scale = np.diag([voxel / s for s in spacing] + [1.0])
    shift = np.eye(4)
    shift[:3, 3] = 0.5 * (np.asarray([voxel] * 3) / np.asarray(spacing) - 1)  # voxel corners
    return out, affine @ shift @ scale, (voxel,) * 3


def load(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """Image reoriented to the ImaginEM axis codes (LAS), so sides match between datasets."""
    img = nib.load(path)
    ornt = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine),
                                           nib.orientations.axcodes2ornt(ORIENTATION))
    img = img.as_reoriented(ornt)
    return (np.asanyarray(img.dataobj).astype(np.float32), img.affine,
            tuple(float(z) for z in img.header.get_zooms()[:3]))


def cache_scan(name: str, flair: Path, t1: Path | None, mask: Path | None, cache: Path,
               brain_mask: Path | None = None, voxel: float | None = None) -> bool:
    """Write one scan as a pseudo-pair. Returns False if it was already cached.

    `t1` None: T1 channels are zero (FLAIR-only data). `mask` None: no lesions (healthy).
    `voxel`: resample to isotropic voxels of this size (images cubic, masks linear > 0.5).
    """
    out = cache / name
    if (out / "meta.json").exists():
        return False
    f, affine, spacing = load(flair)
    t = load(t1)[0] if t1 is not None else np.zeros_like(f)
    m = load(mask)[0] if mask is not None else np.zeros_like(f)
    if not (f.shape == t.shape == m.shape):
        raise ValueError(f"{name}: FLAIR {f.shape}, T1 {t.shape}, mask {m.shape} differ")
    b = load(brain_mask)[0] > 0 if brain_mask is not None else None  # not skull-stripped
    if voxel is not None and not np.allclose(spacing, voxel, atol=1e-3):
        f, new_affine, new_spacing = resample(f, affine, spacing, voxel, 3)
        t = resample(t, affine, spacing, voxel, 3)[0]
        m = resample(m.astype(np.float32), affine, spacing, voxel, 1)[0] > 0.5
        if b is not None:
            b = resample(b.astype(np.float32), affine, spacing, voxel, 1)[0] > 0.5
        affine, spacing = new_affine, new_spacing
    if b is not None:
        f, t = f * b, t * b
    brain = b if b is not None else (f != 0) | (t != 0)
    f, t = f * brain, t * brain  # cubic interpolation can ring outside the brain
    box = brain_bbox(brain)
    stack, stats = [], {}
    for key, vol in zip(CHANNELS, (f, t, f, t), strict=True):
        if not vol.any():  # missing contrast
            stats[key] = None
            stack.append(np.zeros_like(vol[box]))
            continue
        z, mean, std = zscore(vol, brain & (vol != 0))
        stats[key] = {"mean": mean, "std": std}
        stack.append(z[box])
    seg = ((m[box] > 0.5) & (stack[0] != 0)).astype(np.uint8)  # every lesion is label 1
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", np.stack(stack).astype(np.float16))
    np.save(out / "seg.npy", seg)
    meta = {"pair": name, "spacing": spacing, "offset": [s.start for s in box],
            "shape": list(f.shape), "affine": np.asarray(affine).tolist(), "zscore": stats,
            "labels": sorted(int(v) for v in np.unique(seg)), "single_scan": True,
            "t1_missing": t1 is None,
            "lesions": {tp: lesion_index(seg > 0) for tp in ("baseline", "followup")}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return True


def scans_mslesseg(raw: Path) -> list[tuple[str, str, dict[str, Path]]]:
    """(name, split, files) for every MSLesSeg scan."""
    out = []
    for split in ("train", "test"):
        for pdir in sorted((raw / split).glob("P*"), key=lambda p: int(p.name[1:])):
            tps = sorted(d for d in pdir.iterdir() if d.is_dir()) or [pdir]  # test: no T folders
            for d in tps:
                stem = f"{pdir.name}_{d.name}" if d != pdir else pdir.name
                files = {k: d / f"{stem}_{k}.nii.gz" for k in ("FLAIR", "T1", "MASK")}
                out.append((f"MSL_{stem}", split, files))
    return out


def scans_openms(raw: Path) -> list[tuple[str, str, dict[str, Path]]]:
    out = []
    for pdir in sorted(raw.glob("patient*")):
        files = {"FLAIR": pdir / "FLAIR.nii.gz", "T1": pdir / "T1W.nii.gz",
                 "MASK": pdir / "consensus_gt.nii.gz", "BRAIN": pdir / "brainmask.nii.gz"}
        out.append((f"OMSX_{pdir.name}", "test", files))
    return out


def scans_isbi(raw: Path, rater: int) -> list[tuple[str, str, dict[str, Path]]]:
    """Every time point of the five ISBI 2015 training patients (preprocessed, MNI 1 mm)."""
    out = []
    for pdir in sorted(raw.glob("training0*")):
        for flair in sorted((pdir / "preprocessed").glob("*_flair_pp.nii")):
            stem = flair.name.replace("_flair_pp.nii", "")  # training01_01
            files = {"FLAIR": flair, "T1": flair.with_name(f"{stem}_mprage_pp.nii"),
                     "MASK": pdir / "masks" / f"{stem}_mask{rater}.nii"}
            out.append((f"ISBI_{stem.replace('training', '')}", "test", files))
    return out


def scans_lemon(raw: Path, masks: Path, subjects: Path | None, split: str = "test",
                exclude: Path | None = None) -> list[tuple[str, str, dict]]:
    """LEMON subjects with a 3D FLAIR and an HD-BET mask (`<masks>/<subject>_bet.nii.gz`).
    `exclude`: subject ids to leave out (sub-010005 or LEMON_010005), one per line."""
    keep = set(subjects.read_text().split()) if subjects else None
    drop = ({"sub-" + x.removeprefix("LEMON_").removeprefix("sub-")
             for x in exclude.read_text().split()} if exclude else set())
    out = []
    for sdir in sorted(raw.glob("sub-*")):
        if (keep is not None and sdir.name not in keep) or sdir.name in drop:
            continue
        flair = sdir / "ses-01" / "anat" / f"{sdir.name}_ses-01_acq-highres_FLAIR.nii.gz"
        out.append((f"LEMON_{sdir.name[4:]}", split,
                    {"FLAIR": flair, "BRAIN": masks / f"{sdir.name}_bet.nii.gz"}))
    return out


def prepare(args: argparse.Namespace) -> None:
    scans = {"mslesseg": lambda: scans_mslesseg(args.raw),
             "openms_cross": lambda: scans_openms(args.raw),
             "isbi": lambda: scans_isbi(args.raw, args.rater),
             "lemon": lambda: scans_lemon(args.raw, args.masks, args.subjects, args.split,
                                          args.exclude)}[args.source]()
    need = ("FLAIR", "BRAIN") if args.source == "lemon" else ("FLAIR", "T1", "MASK")
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    skipped = []
    args.cache.mkdir(parents=True, exist_ok=True)
    for name, split, files in scans:
        if not all(files[k].exists() for k in need):
            skipped.append(name)
            continue
        new = cache_scan(name, files["FLAIR"], files.get("T1"), files.get("MASK"), args.cache,
                         files.get("BRAIN"), args.voxel)
        splits[split].append(name)
        print(f"{name} ({split}){'' if new else ' already cached'}", flush=True)
    (args.cache / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"{sum(map(len, splits.values()))} scans cached "
          f"({', '.join(f'{k} {len(v)}' for k, v in splits.items())}); "
          f"skipped without {', '.join(need)}: {skipped or 'none'}")


def combine(args: argparse.Namespace) -> None:
    """Symlink the scans of several caches into one; train = union of the train splits,
    val and test = those of the first cache (ImaginEM), so validation stays comparable."""
    args.cache.mkdir(parents=True, exist_ok=True)
    first = json.loads((args.parts[0] / "splits.json").read_text())
    splits = {"train": [], "val": first["val"], "test": first["test"]}
    for i, part in enumerate(args.parts):
        sp = json.loads((part / "splits.json").read_text())
        names = {n for k in ("train", "val", "test") for n in sp[k]} if i == 0 else set(sp["train"])
        for n in sorted(names):
            link = args.cache / n
            if not link.exists():
                link.symlink_to((part / n).resolve(), target_is_directory=True)
        splits["train"] += sp["train"]
    (args.cache / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"combined cache {args.cache}: train {len(splits['train'])}, val {len(splits['val'])}, "
          f"test {len(splits['test'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=["mslesseg", "openms_cross", "isbi", "lemon", "combine"])
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--rater", type=int, default=1, choices=[1, 2], help="ISBI lesion mask")
    ap.add_argument("--masks", type=Path, help="LEMON: folder of HD-BET masks")
    ap.add_argument("--subjects", type=Path, help="LEMON: subject ids to keep, one per line")
    ap.add_argument("--exclude", type=Path, help="LEMON: subject ids to leave out, one per line")
    ap.add_argument("--split", default="test", choices=["train", "test"],
                    help="LEMON: split of the cached subjects (train: healthy training data)")
    ap.add_argument("--voxel", type=float, default=None,
                    help="resample to isotropic voxels of this size (mm); LEMON: 1.0")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--parts", type=Path, nargs="+", help="caches to combine (first = ImaginEM)")
    args = ap.parse_args()
    if args.source == "combine":
        combine(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
