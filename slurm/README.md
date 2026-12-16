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

NiftySeg is built once on FT3 with `sbatch slurm/00b_build_niftyseg.sh` (installs to `~/opt/niftyseg`; needed by `slurm/18_fill_baselines.sbatch`). The `published` renderer of the follow-up evaluation still runs locally. The masks depend
only on the pair, `--seed`, `--limit` and `--grow-mm` (not on the renderers), so use the same
values as the FT3 job: `uv run python -I scripts/synthesis/simulate_followup.py --pairs test --limit 30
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


## All jobs

Each job file starts with a comment that explains it and its options. Numbers give the order in
which the experiments were run; jobs with the same number belong to different experiments.

| Job | What it does |
|---|---|
| `00_setup.sh`, `00b_build_niftyseg.sh` | One-time setup: environment, NiftySeg |
| `01_prepare` | Cache ImaginEM pairs and write the splits (CPU) |
| `02_smoke` | Short training run: GPU memory and speed |
| `03_train` | Train the inpainting model (resumable, chain several jobs) |
| `04_simulate_evaluate` | Inpainting accuracy, synthetic follow-ups and their evaluation |
| `05_newlesion_cases`, `05b_newlesion_diffusion` | New-lesion segmentation cases (real, rule-based, CarveMix; diffusion) |
| `06_newlesion_train` | Train and test one new-lesion segmentation arm |
| `07_real_change` | Paired realism: render real changes and compare with the real follow-up |
| `09_resample_ablation` | RePaint resampling ablation |
| `11_prepare_multisite`, `12_finetune_multisite`, `13_eval_multisite` | Multi-site fine-tuning (MSLesSeg, Open MS) |
| `14_crosssec_cases`, `15_crosssec_diffusion`, `16_crosssec_train` | Cross-sectional segmentation test |
| `17_isbi_lemon` | ISBI 2015 and LEMON experiments (test only) |
| `18_fill_baselines` | NiftySeg and other filling baselines on the inpainting test |
| `19_filling`, `19_filling_cpu` | Lesion filling against a lesion-free reference (GPU / CPU-only) |
| `20_msr_prepare`, `21_msr_render`, `22_msr_train` | MSRepaint-style synthesis comparison with CarveMix |
| `23_msr_carvemix_h` | Harmonised CarveMix arm on its own |
| `23_isbi_aug_train` | ISBI 2015 one-patient augmentation experiment |
| `23_filling_downstream` | Tissue segmentation and Jacobian after filling (CPU) |
| `24_mask_fidelity`, `24_mask_fidelity_cpu` | Real-trained segmenter on the synthetic scans |
| `run_1mm.sh` | Re-run every experiment at 1 mm as one chain of dependent jobs |

Jobs for the CSIC Drago cluster are in `drago/` (see `drago/README.md`).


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
