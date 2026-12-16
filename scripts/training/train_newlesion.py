"""Train a new-lesion segmentation U-Net on one arm (real, synthetic, or both).

    uv run --extra dl python -I scripts/training/train_newlesion.py --train data/newlesion/real \
        --out runs/newlesion/real
    # low-data arm: 25 % of the real patients, plus all synthetic diffusion cases
    uv run --extra dl python -I scripts/training/train_newlesion.py --train data/newlesion/real \
        --fraction 0.25 --add data/newlesion/synth_diffusion --out runs/newlesion/real25_diff
    # smoke test
    uv run --extra dl python -I scripts/training/train_newlesion.py --train data/newlesion/real \
        --out runs/newlesion/smoke --set train.steps=5 train.batch=1 data.patch=32 \
        train.workers=0 train.val_batches=1 train.val_every=5 train.log_every=1

Every arm trains for the same number of steps and the last checkpoint is evaluated, so no arm
is tuned on real data. `--fraction` keeps a share of the *patients* of the --train folders;
--add folders are always used whole. Resumes from <out>/last.pt.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader

from synthsel.segmentation.newlesion import (
    NewLesionPatches,
    build_unet,
    list_cases,
    load_case,
    subset_by_patient,
)


def load_config(path: Path, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(path.read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(value)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/newlesion.yaml"))
    ap.add_argument("--train", type=Path, nargs="+", required=True, help="case folders")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of --train patients")
    ap.add_argument("--add", type=Path, nargs="*", default=[], help="case folders, used whole")
    ap.add_argument("--subset-seed", type=int, default=None,
                    help="seed of the --fraction subset (default: train.seed)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    d, m, t = cfg["data"], cfg["model"], cfg["train"]

    cases = [c for root in args.train for c in list_cases(root)]
    subset_seed = t["seed"] if args.subset_seed is None else args.subset_seed
    cases = subset_by_patient(cases, args.fraction, seed=subset_seed)
    cases += [c for root in args.add for c in list_cases(root)]
    val_cases = list_cases(d["val"])
    args.out.mkdir(parents=True, exist_ok=True)
    m["in_channels"] = int(load_case(cases[0]).image.shape[0])  # 2 new lesions, 1 cross-sect.
    cfg["arm"] = {"train": [str(p) for p in args.train], "fraction": args.fraction,
                  "subset_seed": subset_seed, "add": [str(p) for p in args.add],
                  "n_cases": len(cases)}
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg))
    (args.out / "cases.json").write_text(json.dumps([str(c) for c in cases], indent=0))
    print(f"{len(cases)} training cases, {len(val_cases)} validation cases", flush=True)

    torch.manual_seed(t["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    model = build_unet(tuple(m["features"]), m["in_channels"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    loss_fn = DiceCELoss(sigmoid=True, batch=True)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)

    step = 0
    last = args.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}", flush=True)

    def save(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "config": cfg}, tmp)
        tmp.replace(path)

    def lr_at(s: int) -> float:
        if s < t["warmup"]:
            return t["lr"] * (s + 1) / t["warmup"]
        p = (s - t["warmup"]) / max(1, t["steps"] - t["warmup"])
        return t["lr"] * 0.5 * (1 + math.cos(math.pi * p))

    def make_loader(c, n, seed, augment=True):
        ds = NewLesionPatches(c, size=d["patch"], samples=n, p_pos=d["p_pos"], augment=augment,
                              seed=seed)
        return DataLoader(ds, batch_size=t["batch"], num_workers=t["workers"],
                          pin_memory=device == "cuda", drop_last=True,
                          persistent_workers=t["workers"] > 0)

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        g = torch.random.get_rng_state()
        torch.manual_seed(0)
        losses = []
        for b in make_loader(val_cases, t["val_batches"] * t["batch"], 12345, augment=False):
            x, y = b["image"].to(device), b["label"].to(device)
            with torch.autocast(device, torch.bfloat16, enabled=t["bf16"] and device == "cuda"):
                losses.append(float(loss_fn(model(x).float(), y)))
        torch.random.set_rng_state(g)
        model.train()
        return float(np.mean(losses))

    log_path = args.out / "log.csv"
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["step", "loss", "val_loss", "lr", "sec_per_step"])

    it = iter(make_loader(cases, (t["steps"] - step) * t["batch"], t["seed"] + step))
    model.train()
    running, tick = [], time.time()
    while step < t["steps"]:
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
        b = next(it)
        x, y = b["image"].to(device, non_blocking=True), b["label"].to(device, non_blocking=True)
        with torch.autocast(device, torch.bfloat16, enabled=t["bf16"] and device == "cuda"):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        running.append(loss.item())
        if step % t["log_every"] == 0:
            sps = (time.time() - tick) / t["log_every"]
            val = validate() if val_cases and step % t["val_every"] == 0 else ""
            log.writerow([step, f"{np.mean(running):.5f}", val, f"{lr_at(step):.2e}",
                          f"{sps:.3f}"])
            logf.flush()
            print(f"step {step} loss {np.mean(running):.4f} val {val} {sps:.2f}s/step",
                  flush=True)
            running, tick = [], time.time()
        if step % t["ckpt_every"] == 0 or step == t["steps"]:
            save(last)
    save(last)
    logf.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
