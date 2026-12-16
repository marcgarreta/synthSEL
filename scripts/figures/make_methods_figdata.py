"""Data for the two Materials-and-methods figures, computed with the trained model.

Figure "diffusion" (training and inference of the 3D inpainting model, layout after MSRepaint
Fig. 1): (a) a real ImaginEM training patch x0 with its lesion mask and the forward process with
the model's cosine schedule; (b) the network input channels of one training region of each kind;
(c) one DDIM step of inference with composition; (d) the three tasks on one held-out test patch:
new lesion (L = lesion), growth rim (L = R) and filling (L empty).

Figure "datasets" (synthetic training data, layout after MSRepaint Fig. 3 plus a longitudinal
branch): new lesions from the ImaginEM lesion bank inserted by the diffusion model into (1) a
healthy LEMON brain (FLAIR only) and (2) an ImaginEM test baseline; (3) the longitudinal branch
reuses figures/pipeline_overview.npz.

    uv run --extra dl python -I scripts/figures/make_methods_figdata.py \
        --cache data/interim/imaginem_cache --lemon-cache <lemon cache> \
        --checkpoint runs/inpaint3d/step_120000.pt --out figures/methods_figdata.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from monai.networks.schedulers import DDIMScheduler
from scipy.ndimage import binary_dilation

import synthsel.diffusion.patches as P
from synthsel.data.imaginem import load_cached
from synthsel.diffusion.ddpm import SCHEDULE
from synthsel.diffusion.inpaint import load_model, render_step_diffusion
from synthsel.dynamics.bank import LesionBank
from synthsel.dynamics.evolution import EvolutionConfig, components, evolve_sequence, place_blob
from synthsel.synthesis.copy_paste import STRUCT_26, csf_mask

SIZE = 96


def training_patches(cache: Path, name: str, seed: int) -> dict:
    """One training region of each kind from InpaintPatches (same rule as plot_training_patches)."""
    out = {}
    centres = []
    orig = P.crop

    def spy(array, centre, size, fill=0.0):
        centres.append(np.asarray(centre).copy())
        return orig(array, centre, size, fill)

    P.crop = spy
    for kind in ("lesion", "rim", "healthy"):
        for s in range(seed, seed + 300):
            ds = P.InpaintPatches(str(cache), [name], size=SIZE, kind_p={kind: 1.0}, seed=s)
            centres.clear()
            torch.manual_seed(s)
            b = ds[0]
            r_n, l_n = int(b["region"].sum()), int(b["lesion"].sum())
            if 300 <= r_n <= 1500 and (kind == "healthy" or l_n >= 150):
                break
        out[kind] = {k: b[k].numpy() for k in ("image", "region", "lesion")}
    P.crop = orig
    return out


@torch.no_grad()
def one_step_trace(model, image, region, lesion, steps, at, device, seed=0):
    """Run DDIM sampling and keep, at step `at`: the network input x_t, the denoised x_{t-1},
    the known image noised to t-1, and the composition. Also returns the final result."""
    x_in = torch.from_numpy(image[None]).float().to(device)
    r = torch.from_numpy(region[None, None].astype(np.float32)).to(device)
    le = torch.from_numpy(lesion[None, None].astype(np.float32)).to(device)
    av = torch.ones(1, model.C, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    sched = DDIMScheduler(num_train_timesteps=model.T, **SCHEDULE)
    sched.set_timesteps(steps, device=device)
    cond = model.condition(x_in, r, le, av)
    x = torch.randn(x_in.shape, device=device, generator=g)
    ts = list(sched.timesteps)
    keep = {}
    for i, t in enumerate(ts):
        tb = torch.full((1,), int(t), device=device, dtype=torch.long)
        v = model.net(torch.cat([x, cond], 1), tb)
        if i == at:
            keep["x_t"] = x[0].cpu().numpy()
            keep["t"] = int(t)
        x, _ = sched.step(v, int(t), x, eta=0.0, generator=g)
        if i < len(ts) - 1:
            tn = torch.full((1,), int(ts[i + 1]), device=device, dtype=torch.long)
            noise = torch.randn(x_in.shape, device=device, generator=g)
            known = sched.add_noise(x_in, noise, tn)
            if i == at:
                keep["x_prev"] = x[0].cpu().numpy()
                keep["known_prev"] = known[0].cpu().numpy()
            x = r * x + (1 - r) * known
            if i == at:
                keep["composed"] = x[0].cpu().numpy()
    keep["final"] = (r * x + (1 - r) * x_in)[0].cpu().numpy()
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("data/interim/imaginem_cache"))
    ap.add_argument("--lemon-cache", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("figures/methods_figdata.npz"))
    ap.add_argument("--parts", nargs="+", default=["train", "tasks", "datasets"],
                    choices=["train", "tasks", "datasets"],
                    help="recompute only these parts and keep the rest of an existing --out")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    splits = json.loads((args.cache / "splits.json").read_text())
    data = dict(np.load(args.out, allow_pickle=True)) if args.out.exists() else {}

    # ---------------- (a, b) training patches and forward process
    if "train" in args.parts:
        tr = training_patches(args.cache, splits["train"][0], args.seed)
        for kind, d in tr.items():
            for k, v in d.items():
                data[f"train_{kind}_{k}"] = v.astype(np.float32)
        x0 = torch.from_numpy(tr["lesion"]["image"][None]).float()
        noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(0))
        fwd_t = [0, 299, 300, 999]
        data["fwd_t"] = np.array(fwd_t)
        data["fwd"] = np.stack([
            (x0 if t == 0 else model.scheduler.add_noise(x0, noise, torch.tensor([t])))[0, 0].numpy()
            for t in fwd_t])
        print("training patches and forward process", flush=True)

    if "tasks" in args.parts:
        # ---------------- (c, d) held-out test patch: one lesion of median size
        name = splits["test"][0]
        pair = load_cached(args.cache, name)
        seg = np.asarray(pair.seg)
        comps = components(seg == 1)
        sizes = np.bincount(comps.ravel())[1:]
        ok = [i + 1 for i, s in enumerate(sizes) if 60 <= s <= 400]
        lid = min(ok, key=lambda i: abs(sizes[i - 1] - np.median(sizes[np.array(ok) - 1])))
        les_full = comps == lid
        image_full = np.asarray(pair.image[list(P.TIMEPOINTS["baseline"])], np.float32)
        cen = np.round(np.argwhere(les_full).mean(0)).astype(int)
        img = P.crop(image_full, cen, SIZE)
        les = P.crop(les_full, cen, SIZE)
        other = P.crop((seg > 0) & ~les_full, cen, SIZE)
        brain = img[0] != 0
        data["test_image"] = img
        data["test_lesion"] = les.astype(np.uint8)

        # growth rim: 2 voxels outside the lesion, inside the brain and off other lesions
        rim = binary_dilation(les, STRUCT_26, iterations=2) & ~les & brain & ~other
        # filling: lesion plus a 1-voxel margin
        fill = binary_dilation(les, STRUCT_26, iterations=1) & brain & ~other
        # new lesion: the same lesion shape moved to lesion-free white matter of the patch
        rng = np.random.default_rng(args.seed)
        idx = np.argwhere(les)
        a, b = idx.min(0), idx.max(0) + 1
        blob = les[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
        wm = brain & (img[0] > np.percentile(img[0][brain], 40)) & (img[0] < np.percentile(img[0][brain], 90))
        allowed = wm & ~binary_dilation(les | other, STRUCT_26, iterations=4)
        centre_box = np.zeros_like(allowed)
        centre_box[26:70, 26:70, 26:70] = True  # keep the new lesion away from the patch border
        allowed &= centre_box
        sl = place_blob(blob, allowed, rng)
        if sl is None:
            raise SystemExit("could not place the new lesion in this patch")
        new = np.zeros_like(les)
        new[sl] = blob
        new_r = binary_dilation(new, STRUCT_26, iterations=1) & brain
        tasks = {"new": (new_r, new), "grow": (rim, rim), "fill": (fill, np.zeros_like(fill))}
        for k, (r, lm) in tasks.items():
            tr_ = one_step_trace(model, img * ~r, r, lm, args.steps, at=args.steps // 2, device=device,
                                 seed=args.seed)
            data[f"task_{k}_region"] = r.astype(np.uint8)
            data[f"task_{k}_lesion"] = lm.astype(np.uint8)
            data[f"task_{k}_out"] = tr_["final"]
            if k == "new":  # the inference panel (c) uses this run
                for kk in ("x_t", "x_prev", "known_prev", "composed"):
                    data[f"inf_{kk}"] = tr_[kk]
                data["inf_t"] = np.array(tr_["t"])
            print(f"task {k}: {int(r.sum())} voxels", flush=True)


    if "datasets" in args.parts:
        # ---------------- datasets figure: new lesions in a healthy and in an MS brain
        bank = LesionBank(str(args.cache), splits["train"], max_lesions=300, seed=args.seed)
        ecfg = EvolutionConfig(p_grow=0.0, p_shrink=0.0, n_new=(5, 5))
        for tag, cache, case, avail in (("healthy", args.lemon_cache, None, (True, False)),
                                        ("ms", args.cache, splits["test"][0], (True, True))):
            cname = case or json.loads((cache / "splits.json").read_text())["test"][0]
            p = load_cached(cache, cname, mmap=False)
            im = p.image[:2].astype(np.float32)
            br = im[0] != 0
            base = components(p.lesions("baseline"))
            t1_missing = not avail[1]
            allowed = br & ~csf_mask(im[0 if t1_missing else 1], br) & ~(p.seg > 1)
            step = evolve_sequence(base, allowed, p.spacing, 1, np.random.default_rng(args.seed),
                                   ecfg, bank.sample)[0]
            new_ids = [c.lesion for c in step.changes if c.kind == "new"]
            newm = np.isin(step.labels, new_ids)
            out = render_step_diffusion(model, im, step, br, cfg["patch"], steps=args.steps,
                                        device=device, seed=args.seed, batch=1, available=avail)
            area = br.sum((0, 1))  # a cerebral slice: brain area at least 75 % of the largest
            score = newm.sum((0, 1)) * (area >= 0.75 * area.max())
            z = int(np.argmax(score if score.any() else newm.sum((0, 1))))
            data[f"ds_{tag}_before"] = im[0][:, :, z]
            data[f"ds_{tag}_after"] = out[0][:, :, z]
            data[f"ds_{tag}_new"] = newm[:, :, z].astype(np.uint8)
            data[f"ds_{tag}_old"] = (base[:, :, z] > 0).astype(np.uint8)
            data[f"ds_{tag}_name"] = np.array(cname)
            print(f"dataset {tag} ({cname}): {len(new_ids)} new lesions, slice {z}", flush=True)


    data["test_name"] = np.array(splits["test"][0])
    data["train_name"] = np.array(splits["train"][0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    print("saved", args.out)


if __name__ == "__main__":
    main()
