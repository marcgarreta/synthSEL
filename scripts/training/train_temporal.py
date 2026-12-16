"""Fine-tune the inpainting model with temporal conditioning (previous visit as input).

3D analogue of Long-MS-Diff (synthsel.diffusion.temporal): the trained inpainting model gets three
more input channels (previous FLAIR, T1 and lesion mask), initialised at zero, and is fine-tuned
to generate the real follow-up patch of ImaginEM pairs from its baseline.

    uv run --extra dl python -I scripts/training/train_temporal.py --init runs/inpaint3d/step_120000.pt \
        --set train.out=runs/temporal train.steps=40000

The rest as scripts/training/train_inpainting.py (resume from <out>/last.pt, checkpoints, log.csv).
The original docstring follows.

Train the 3D mask-conditioned diffusion inpainting model on ImaginEM patches.

    uv run --extra dl python -I scripts/training/train_inpainting.py --config configs/inpaint3d.yaml
    # smoke test on CPU / small GPU:
    uv run --extra dl python -I scripts/training/train_inpainting.py --config configs/inpaint3d.yaml \
        --set train.steps=20 train.batch=1 data.patch=32 model.channels=[16,16,32] \
        model.attention=[false,false,true] model.norm_groups=8 model.head_channels=8 train.workers=0

Resumes automatically from <out>/last.pt, so the job can be resubmitted after a walltime limit
or a preemption. Writes <out>/{last.pt, step_XXXXXX.pt, log.csv, config.yaml}.

Several GPUs (DistributedDataParallel): launch with torchrun; `train.batch` is per GPU, so the
effective batch is batch x accum x GPUs. Checkpoints are the same as with one GPU.

    uv run --extra dl torchrun --standalone --nproc-per-node 4 scripts/training/train_inpainting.py ...
"""

import argparse
import copy
import csv
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from synthsel.diffusion.ddpm import build_from_config, ema_update, expand_input_channels
from synthsel.diffusion.temporal import PRIOR_CHANNELS, TemporalPatches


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


def loader(cfg: dict, pairs: list[str], n: int, seed: int, augment: bool = False,
           train: bool = True) -> DataLoader:
    """Training patches; `train=False` (validation) keeps the original three kinds and every
    source equally likely, so the validation loss stays comparable between configs."""
    d, t = cfg["data"], cfg["train"]
    ds = TemporalPatches(d["cache"], pairs, size=d["patch"], samples_per_epoch=n,
                         p_new=d.get("p_new", 0.5), p_prior=d.get("p_prior", 0.35) if train
                         else 0.0, seed=seed)
    return DataLoader(ds, batch_size=t["batch"], num_workers=t["workers"], pin_memory=True,
                      persistent_workers=t["workers"] > 0, drop_last=True)


def raise_file_limit() -> None:
    """Every worker memory-maps two files per scan it opens; with several datasets that can
    exceed the default soft limit of open files (1024)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard == resource.RLIM_INFINITY or hard > soft:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard if hard != resource.RLIM_INFINITY
                                                    else max(soft, 65536), hard))


def unwrapped(state: dict) -> dict:
    """State dict of the model with the DDP wrapper removed from the key names."""
    return {k.replace("net.module.", "net.", 1): v for k, v in state.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/inpaint3d.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.batch=2")
    ap.add_argument("--init", type=Path, help="trained inpainting checkpoint to start from")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    cfg["model"]["prior_channels"] = PRIOR_CHANNELS
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    raise_file_limit()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        device = f"cuda:{local}"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    main_rank = rank == 0
    dev_type = "cuda" if device.startswith("cuda") else "cpu"

    out = Path(t["out"])
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "world_size": world}))

    torch.manual_seed(t["seed"])
    if dev_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if main_rank:
            print(torch.cuda.get_device_name(0),
                  f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB",
                  f"x {world}", flush=True)

    splits = json.loads(Path(d["splits"]).read_text())
    model = build_from_config(m).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=0.0)
    if main_rank:
        print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M",
              flush=True)

    step = 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if main_rank:
            print(f"resumed from step {step}", flush=True)
    elif args.init is not None:  # start from the trained model, new input channels at zero
        ck = torch.load(args.init, map_location=device, weights_only=False)
        src = ck["ema"] if "ema" in ck else ck["model"]
        state = expand_input_channels(src, PRIOR_CHANNELS)
        model.load_state_dict(state)
        ema.load_state_dict(state)
        if main_rank:
            print(f"initialised from {args.init} (+{PRIOR_CHANNELS} zero input channels)",
                  flush=True)
    if world > 1:  # gradients are averaged over GPUs inside model.net's backward
        model.net = DistributedDataParallel(model.net, device_ids=[int(device.split(":")[1])])

    def save(path: Path) -> None:
        if not main_rank:
            return
        ck = {"model": unwrapped(model.state_dict()), "ema": ema.state_dict(),
              "opt": opt.state_dict(), "step": step, "config": {**m, "patch": d["patch"]}}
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
        vl = loader(cfg, splits["val"], t["val_batches"] * t["batch"], seed=12345, train=False)
        losses = []
        g = torch.random.get_rng_state()
        torch.manual_seed(0)  # same timesteps/noise every validation
        for b in vl:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(dev_type, torch.bfloat16,
                                enabled=t["bf16"] and dev_type == "cuda"):
                losses.append(float(ema.loss(b["image"], b["region"], b["lesion"], b["brain"],
                                             present=b["present"], prior=b["prior"])))
        torch.random.set_rng_state(g)
        model.train()
        return float(np.mean(losses))

    log_path = out / "log.csv"
    new_log = not log_path.exists()
    logf = open(log_path if main_rank else os.devnull, "a", newline="")
    log = csv.writer(logf)
    if new_log and main_rank:
        log.writerow(["step", "loss", "val_loss", "lr", "sec_per_step"])

    accum = int(t.get("accum", 1))  # effective batch = batch * accum * GPUs
    # each GPU draws its own patches (different seed per rank and per resume)
    train = loader(cfg, splits["train"], (t["steps"] - step) * t["batch"] * accum,
                   seed=t["seed"] + step + 1_000_003 * rank,
                   augment=bool(d.get("augment", False)))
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
            with torch.autocast(dev_type, torch.bfloat16,
                                enabled=t["bf16"] and dev_type == "cuda"):
                loss = model.loss(b["image"], b["region"], b["lesion"], b["brain"],
                                  present=b["present"], prior=b["prior"]) / accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        opt.step()
        ema_update(ema, model, t["ema"] if step > t["warmup"] else 0.0)
        step += 1
        running.append(total)
        if step % t["log_every"] == 0 and main_rank:
            sps = (time.time() - tick) / t["log_every"]
            val = validate() if step % t["val_every"] == 0 else ""
            log.writerow([step, f"{np.mean(running):.5f}", val, f"{lr_at(step):.2e}",
                          f"{sps:.3f}"])
            logf.flush()
            mem = (f" {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                   if dev_type == "cuda" else "")
            print(f"step {step} loss {np.mean(running):.4f} val {val} {sps:.2f}s/step{mem}",
                  flush=True)
            running, tick = [], time.time()
        elif step % t["log_every"] == 0:  # other GPUs: only keep the window short
            running, tick = [], time.time()
        if step % t["ckpt_every"] == 0 or step == t["steps"]:
            save(last)
            if step % (t["ckpt_every"] * 10) == 0 or step == t["steps"]:
                save(out / f"step_{step:06d}.pt")
    save(last)
    logf.close()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if main_rank:
        print("done", flush=True)


if __name__ == "__main__":
    main()
