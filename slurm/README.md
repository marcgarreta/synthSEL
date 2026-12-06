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

## Downstream test: new-lesion segmentation

Same 3D U-Net trained on real or synthetic follow-ups, always tested on real pairs
(`docs/design_dynamic_lesions.md`, "Downstream test").

```bash
sbatch slurm/05_newlesion_cases.sbatch                # CPU: real + heuristic + CarveMix cases
CKPT=$LUSTRE/synthsel_runs/inpaint3d/step_120000.pt sbatch slurm/05b_newlesion_diffusion.sbatch
# MSSEG-2 (external test) is prepared locally (HD-BET on the Mac) and copied to $LUSTRE/newlesion/msseg2
for a in real heuristic carvemix diffusion real25 real25_heuristic real25_carvemix real25_diffusion; do
  ARM=$a sbatch slurm/06_newlesion_train.sbatch       # train + evaluate on real_test (+ msseg2)
done
```

Each arm uses one GPU; the group GPU limit (`AssocGrpGRES`) queues the rest automatically.
Synthetic-only arms need their cases first (05 / 05b); `--dependency=afterok:<job>` chains them.

Monitor: `squeue -u $USER`, `tail -f logs/synthsel-train-*.out`,
`column -s, -t $LUSTRE/synthsel_runs/inpaint3d/log.csv | tail`.

Interactive debugging: `salloc -p short --gres=gpu:a100:1 -c 32 --mem=120G -t 02:00:00` (FT3 requires 32 CPUs per GPU).

## External check: TimeLesSeg on the synthetic follow-ups

TimeLesSeg (Caselles-Ballester et al., 2026; code GPL-3.0, weights CC BY-SA 4.0 on Zenodo
20310951) segments each time point with the previous prediction as prior. Its own environment,
once, on the login node:

```bash
cd $LUSTRE/tools && git clone https://github.com/NeuroADaS-Lab/TimeLesSeg.git
uv venv --python 3.12 tls-venv && VIRTUAL_ENV=$PWD/tls-venv uv pip install torch -e TimeLesSeg
cd TimeLesSeg && ../tls-venv/bin/python -c "from timelesseg import trained_models as m; \
  from timelesseg.download_weights import download_parameters as d; \
  d(m.ZENODO_DOWNLOAD_URL, target_folder=m.MODELS_FOLDER)"
```

Then (FLAIR only by default; t0 cross-sectional, t1-t3 longitudinal; real test pairs as reference):

```bash
SIM_TAGS="final120k_pv final120k_grow05" sbatch slurm/08_timelesseg.sbatch
```

Results: `results/timelesseg_<tag>/` (per-lesion change against `changes.json`) and
`results/timelesseg_real/`.

## Outputs

| Path | Content |
|---|---|
| `$LUSTRE/synthsel_runs/inpaint3d/` | `last.pt`, `step_*.pt`, `log.csv`, `config.yaml` |
| `results/inpainting_<ckpt>/` | `summary.json`, `per_region.csv`, `examples.npz` |
| `$LUSTRE/synthsel_sim/<ckpt>/<pair>/` | synthetic t1-t3 (both renderers), labels, `changes.json` |
| `results/followup_<ckpt>/` | `summary.json`, `per_lesion.csv` |
| `$LUSTRE/newlesion/<source>/<case>/` | `image.npy` (FLAIR t0, t1), `label.npy` (new lesions), `meta.json` |
| `$LUSTRE/synthsel_runs/newlesion/<arm>/` | `last.pt`, `log.csv`, `config.yaml`, `cases.json` |
| `results/newlesion/<arm>/<test set>/` | `summary.json`, `per_case.csv`, a few `*_pred.npz` |
