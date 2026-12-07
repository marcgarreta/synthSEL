"""Train the 3D mask-conditioned diffusion inpainting model on ImaginEM patches.

    uv run --extra dl python -I scripts/train_inpainting.py --config configs/inpaint3d.yaml
    # smoke test on CPU / small GPU:
    uv run --extra dl python -I scripts/train_inpainting.py --config configs/inpaint3d.yaml \
        --set train.steps=20 train.batch=1 data.patch=32 model.channels=[16,16,32] \
        model.attention=[false,false,true] model.norm_groups=8 model.head_channels=8 train.workers=0

Resumes automatically from <out>/last.pt, so the job can be resubmitted after a walltime limit
or a preemption. Writes <out>/{last.pt, step_XXXXXX.pt, log.csv, config.yaml}.
"""

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from synthsel.diffusion.ddpm import build_from_config, ema_update
from synthsel.diffusion.patches import InpaintPatches


def load_config(path: Path, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(path.read_text())
    for item in overrides:  # key.sub=value, value parsed as YAML
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(value)
    return cfg


def loader(cfg: dict, pairs: list[str], n: int, seed: int, augment: bool = False) -> DataLoader:
    d, t = cfg["data"], cfg["train"]
    ds = InpaintPatches(d["cache"], pairs, size=d["patch"], samples_per_epoch=n,
                        kind_p=d.get("kind_p"), seed=seed, augment=augment)
    return DataLoader(ds, batch_size=t["batch"], num_workers=t["workers"], pin_memory=True,
                      persistent_workers=t["workers"] > 0, drop_last=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/inpaint3d.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.batch=2")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    out = Path(t["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))

    torch.manual_seed(t["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        print(torch.cuda.get_device_name(0),
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB", flush=True)

    splits = json.loads(Path(d["splits"]).read_text())
    model = build_from_config(m).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=0.0)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)

    step = 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}", flush=True)

    def save(path: Path) -> None:
        ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
              "step": step, "config": {**m, "patch": d["patch"]}}
        tmp = path.with_suffix(".tmp")
        torch.save(ck, tmp)
        tmp.replace(path)  # atomic: a killed job never leaves a corrupt checkpoint

    def lr_at(s: int) -> float:  # linear warmup, then cosine to 10 %
        if s < t["warmup"]:
            return t["lr"] * (s + 1) / t["warmup"]
        p = (s - t["warmup"]) / max(1, t["steps"] - t["warmup"])
        return t["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        vl = loader(cfg, splits["val"], t["val_batches"] * t["batch"], seed=12345)
        losses = []
        g = torch.random.get_rng_state()
        torch.manual_seed(0)  # same timesteps/noise every validation
        for b in vl:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device, torch.bfloat16, enabled=t["bf16"] and device == "cuda"):
                losses.append(float(ema.loss(b["image"], b["region"], b["lesion"], b["brain"])))
        torch.random.set_rng_state(g)
        model.train()
        return float(np.mean(losses))

    log_path = out / "log.csv"
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["step", "loss", "val_loss", "lr", "sec_per_step"])

    accum = int(t.get("accum", 1))  # gradient accumulation: effective batch = batch * accum
    train = loader(cfg, splits["train"], (t["steps"] - step) * t["batch"] * accum,
                   seed=t["seed"] + step, augment=bool(d.get("augment", False)))
    it = iter(train)
    model.train()
    running, tick = [], time.time()
    while step < t["steps"]:
        for gparam in opt.param_groups:
            gparam["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accum):
            try:
                batch = next(it)
            except StopIteration:
                break
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device, torch.bfloat16,
                                enabled=t["bf16"] and device == "cuda"):
                loss = model.loss(b["image"], b["region"], b["lesion"], b["brain"]) / accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        opt.step()
        ema_update(ema, model, t["ema"] if step > t["warmup"] else 0.0)
        step += 1
        running.append(total)
        if step % t["log_every"] == 0:
            sps = (time.time() - tick) / t["log_every"]
            val = validate() if step % t["val_every"] == 0 else ""
            log.writerow([step, f"{np.mean(running):.5f}", val, f"{lr_at(step):.2e}",
                          f"{sps:.3f}"])
            logf.flush()
            mem = (f" {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                   if device == "cuda" else "")
            print(f"step {step} loss {np.mean(running):.4f} val {val} {sps:.2f}s/step{mem}",
                  flush=True)
            running, tick = [], time.time()
        if step % t["ckpt_every"] == 0 or step == t["steps"]:
            save(last)
            if step % (t["ckpt_every"] * 10) == 0 or step == t["steps"]:
                save(out / f"step_{step:06d}.pt")
    save(last)
    logf.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
