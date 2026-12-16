# synthSEL v2 on Drago (CSIC)

Plan and decisions: `docs/plan_drago_2026-12-11.md`. Everything here runs from the repository
root of `~/synthSEL` on Drago (`ssh mgarreta@drago.csic.es`); data, caches and checkpoints in
`~/data` (`$LUSTRE` in `env.sh`), because `/lustre/scratch-global/$USER` is not writable.

| Step | Where | Command |
|---|---|---|
| Code | Mac | `bash slurm/drago/sync_data.sh code` |
| Environment (once, and after any `uv sync`) | Drago login | `export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=$HOME/.uv-cache; uv sync --extra dl --group dev`, then the CUDA 12.6 build of the same torch (the GPU driver is 565 = CUDA 12.7, too old for the lock's CUDA 13 wheel): `uv pip install --python .venv/bin/python --reinstall-package torch --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match "torch==2.14.1+cu126"`. Jobs set `UV_NO_SYNC=1` so `uv run` keeps it |
| Public data | Mac | `bash slurm/drago/sync_data.sh mslesseg openms brainweb` |
| Smoke test (2 L40, public data) | Drago | `sbatch slurm/drago/smoke_v2.sbatch` |
| Patient data (after D1) | Mac | `PATIENT_DATA_OK=1 bash slurm/drago/sync_data.sh imaginem lemon_filling` |
| LEMON training cache (after D2) | Mac, then copy | `prepare_scans.py lemon --split train --exclude <15 test ids> --voxel 1.0 ...` |
| Combined cache (R3) | Drago | `uv run python -I scripts/data/prepare_scans.py combine --cache ~/data/combined_cache_v2 --parts ~/data/imaginem_cache_1mm ~/data/mslesseg_cache ~/data/lemon_train_cache` |
| Training | Drago | `RUN=R1 sbatch slurm/drago/train_v2.sbatch` (also R2, R3) |
| Evaluation | Drago | `RUN=R3 sbatch slurm/drago/eval_v2.sbatch` |
| Results | Mac | `rsync -a mgarreta@drago.csic.es:synthSEL/results_drago/ results_drago/` |

Partitions: `gpu` (H200 x8 per node, 96 CPUs; A100 x4 per node, 56 CPUs; 7 days) and
`interactive` (2 x L40, 96 CPUs). The scheduler's start estimate for `gpu` was about two weeks
on 2026-12-11; `sbatch --test-only ...` gives the current one.

Monitor: `squeue -u $USER`, `tail -f logs/v2-train-*.out`,
`column -s, -t ~/data/synthsel_runs/inpaint3d_v2_R3/log.csv | tail`.
