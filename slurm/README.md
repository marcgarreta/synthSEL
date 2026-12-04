# Running on CESGA FinisTerrae III

All GPUs are A100 (40 or 80 GB; `nvidia-smi` in the job tells which). Jobs use one GPU.
Paths live in `slurm/env.sh` (`$LUSTRE` for data, cache, checkpoints).

## Once

```bash
# from your machine: code and raw data (patient data never goes to git)
git push                                  # then on FT3: git clone ... ~/synthSEL
rsync -av --progress data/raw/imaginem_longitudinal/ <user>@ft3.cesga.es:<clone>/data/raw/imaginem_longitudinal/

# on the FT3 login node
cd ~/synthSEL && bash slurm/00_setup.sh   # uv, Python, CUDA torch, unit tests
```

## Pipeline

```bash
sbatch slurm/01_prepare.sbatch                       # CPU, ~10 min: cache + splits.json
sbatch slurm/02_smoke.sbatch                         # 30 min GPU: memory and s/step check
j=$(sbatch --parsable slurm/03_train.sbatch)         # 1 day, resumes from last.pt
sbatch --dependency=afterany:$j slurm/03_train.sbatch   # chain to continue
# as soon as a checkpoint exists (every 2000 steps; step_XXXXXX.pt every 20000):
CKPT=$LUSTRE/synthsel_runs/inpaint3d/step_020000.pt sbatch slurm/04_simulate_evaluate.sbatch
# options: LIMIT=2 (pairs), SKIP_INPAINT=1 (inpainting eval already done, saves ~3 h),
# GROW_MM="0.1 0.3" (growth mm/step), RENDER="heuristic diffusion" (default), TAG=name
```

NiftySeg is not installed on FT3, so the `published` renderer runs locally. The masks depend
only on the pair, `--seed`, `--limit` and `--grow-mm` (not on the renderers), so use the same
values as the FT3 job: `uv run python -I scripts/simulate_followup.py --pairs test --limit 30
--render published --out data/synthetic/followup_<tag>`.

Monitor: `squeue -u $USER`, `tail -f logs/synthsel-train-*.out`,
`column -s, -t $LUSTRE/synthsel_runs/inpaint3d/log.csv | tail`.

Interactive debugging: `salloc -p short --gres=gpu:a100:1 -c 32 --mem=120G -t 02:00:00` (FT3 requires 32 CPUs per GPU).

## Outputs

| Path | Content |
|---|---|
| `$LUSTRE/synthsel_runs/inpaint3d/` | `last.pt`, `step_*.pt`, `log.csv`, `config.yaml` |
| `results/inpainting_<ckpt>/` | `summary.json`, `per_region.csv`, `examples.npz` |
| `$LUSTRE/synthsel_sim/<ckpt>/<pair>/` | synthetic t1-t3 (both renderers), labels, `changes.json` |
| `results/followup_<ckpt>/` | `summary.json`, `per_lesion.csv` |
