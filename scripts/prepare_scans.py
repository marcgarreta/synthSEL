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

    uv run python -I scripts/prepare_scans.py mslesseg \
        --raw "$LUSTRE/mslesseg/raw/MSLesSeg Dataset" --cache $LUSTRE/mslesseg_cache
    uv run python -I scripts/prepare_scans.py openms_cross --cache data/interim/openms_cache \
        --raw data/raw/openms_cross_sectional/coregistered_resampled
    # combined training cache: ImaginEM + MSLesSeg train (symlinks), ImaginEM val and test
    uv run python -I scripts/prepare_scans.py combine --cache $LUSTRE/combined_cache \
        --parts $LUSTRE/imaginem_cache $LUSTRE/mslesseg_cache
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from synthsel.data.imaginem import CHANNELS, brain_bbox, lesion_index, zscore

ORIENTATION = ("L", "A", "S")  # axis codes of the ImaginEM volumes, cached as delivered


def load(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """Image reoriented to the ImaginEM axis codes (LAS), so sides match between datasets."""
    img = nib.load(path)
    ornt = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine),
                                           nib.orientations.axcodes2ornt(ORIENTATION))
    img = img.as_reoriented(ornt)
    return (np.asanyarray(img.dataobj).astype(np.float32), img.affine,
            tuple(float(z) for z in img.header.get_zooms()[:3]))


def cache_scan(name: str, flair: Path, t1: Path, mask: Path, cache: Path,
               brain_mask: Path | None = None) -> bool:
    """Write one scan as a pseudo-pair. Returns False if it was already cached."""
    out = cache / name
    if (out / "meta.json").exists():
        return False
    f, affine, spacing = load(flair)
    t, _, _ = load(t1)
    m, _, _ = load(mask)
    if not (f.shape == t.shape == m.shape):
        raise ValueError(f"{name}: FLAIR {f.shape}, T1 {t.shape}, mask {m.shape} differ")
    if brain_mask is not None:  # not skull-stripped as delivered
        b, _, _ = load(brain_mask)
        f, t = f * (b > 0), t * (b > 0)
    brain = (f != 0) | (t != 0)
    box = brain_bbox(brain)
    stack, stats = [], {}
    for key, vol in zip(CHANNELS, (f, t, f, t), strict=True):
        z, mean, std = zscore(vol, vol != 0)
        stats[key] = {"mean": mean, "std": std}
        stack.append(z[box])
    seg = ((m[box] > 0.5) & (stack[0] != 0)).astype(np.uint8)  # every lesion is label 1
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", np.stack(stack).astype(np.float16))
    np.save(out / "seg.npy", seg)
    meta = {"pair": name, "spacing": spacing, "offset": [s.start for s in box],
            "shape": list(f.shape), "affine": np.asarray(affine).tolist(), "zscore": stats,
            "labels": sorted(int(v) for v in np.unique(seg)), "single_scan": True,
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


def prepare(args: argparse.Namespace) -> None:
    scans = scans_mslesseg(args.raw) if args.source == "mslesseg" else scans_openms(args.raw)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    skipped = []
    args.cache.mkdir(parents=True, exist_ok=True)
    for name, split, files in scans:
        if not all(files[k].exists() for k in ("FLAIR", "T1", "MASK")):
            skipped.append(name)
            continue
        new = cache_scan(name, files["FLAIR"], files["T1"], files["MASK"], args.cache,
                         files.get("BRAIN"))
        splits[split].append(name)
        print(f"{name} ({split}){'' if new else ' already cached'}", flush=True)
    (args.cache / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"{sum(map(len, splits.values()))} scans cached "
          f"({', '.join(f'{k} {len(v)}' for k, v in splits.items())}); "
          f"skipped without FLAIR, T1 or mask: {skipped or 'none'}")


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
    ap.add_argument("source", choices=["mslesseg", "openms_cross", "combine"])
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--parts", type=Path, nargs="+", help="caches to combine (first = ImaginEM)")
    args = ap.parse_args()
    if args.source == "combine":
        combine(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
