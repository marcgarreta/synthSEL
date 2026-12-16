#!/bin/bash
# Re-run every experiment with ImaginEM resampled to 1 mm isotropic voxels,
# from the cache to the last evaluation, as one chain of SLURM jobs with dependencies.
# Everything is written to new folders (*_1mm, results_1mm/), so the native-resolution results
# stay untouched. Run from the repository root on the FT3 login node:
#   bash slurm/run_1mm.sh            # prints the job ids; logs in logs/
set -eo pipefail
cd "$(dirname "$0")/.."
export VOXEL=1.0
export CACHE="$LUSTRE/imaginem_cache_1mm" RUNS="$LUSTRE/synthsel_runs_1mm"
export SIM="$LUSTRE/synthsel_sim_1mm" RESULTS="$PWD/results_1mm"
export NL="$LUSTRE/newlesion_1mm" XS="$LUSTRE/crosssec_1mm"
export COMBINED="$LUSTRE/combined_cache_1mm"
mkdir -p "$NL" "$RESULTS" logs
# MSSEG-2 cases do not depend on ImaginEM (already at 1 mm): reuse them.
[[ -d "$NL/msseg2" ]] || cp -r "$LUSTRE/newlesion/msseg2" "$NL/msseg2"
CK="$RUNS/inpaint3d/step_120000.pt"
sb() { sbatch --parsable "$@"; }
dep() { local IFS=:; echo "--dependency=afterok:$*"; }

# 1. cache (CPU)
P=$(sb slurm/01_prepare.sbatch)
# 2. generator, 120k steps in two chained 24 h jobs (resumes from last.pt)
T1=$(sb "$(dep "$P")" slurm/03_train.sbatch)
T2=$(sb --dependency=afterany:"$T1" slurm/03_train.sbatch)
GEN=$(dep "$T2")
# 3. CPU work that needs only the cache
NC=$(sb "$(dep "$P")" slurm/05_newlesion_cases.sbatch)
MP=$(sb "$(dep "$P")" slurm/11_prepare_multisite.sbatch)
# 4. inpainting accuracy (ImaginEM, MSLesSeg, Open MS) and its ablations
J=(); J+=($(CKPT="$RUNS/inpaint3d/step_060000.pt" TAG=trial1mm60k PARTS=imaginem \
  sb --dependency=afterany:"$T1" slurm/13_eval_multisite.sbatch))
J+=($(CKPT="$CK" TAG=final1mm PARTS="imaginem mslesseg openms" sb "$GEN" slurm/13_eval_multisite.sbatch))
# established fills as baselines (needs slurm/00b_build_niftyseg.sh to have been run once)
J+=($(CKPT="$CK" TAG=final1mm sb "$GEN" slurm/18_fill_baselines.sbatch))
J+=($(CKPT="$CK" RESAMPLE=2 TAG=final1mm_resample2 sb "$GEN" slurm/09_resample_ablation.sbatch))
J+=($(sb "$GEN" -J synthsel-flaironly -p short --gres=gpu:a100:1 -c 32 --mem=120G -t 08:00:00 \
  -o logs/%x-%j.out --wrap "source slurm/env.sh; require_gpu; set -eo pipefail; \
  uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py --cache \$CACHE --checkpoint $CK \
  --n 300 --flair-only --out \$RESULTS/inpainting_final1mm_flaironly"))
# 5. synthetic follow-ups: large binary growth, sub-voxel binary growth, partial volume
S05=$(CKPT="$CK" TAG=final1mm_grow05 LIMIT=20 GROW_MM="0.5 2.0" SKIP_INPAINT=1 \
  sb "$GEN" slurm/04_simulate_evaluate.sbatch)
S01=$(CKPT="$CK" TAG=final1mm_grow01 LIMIT=30 GROW_MM="0.1 0.3" SKIP_INPAINT=1 \
  sb "$GEN" slurm/04_simulate_evaluate.sbatch)
SPV=$(CKPT="$CK" TAG=final1mm_pv LIMIT=30 SIM_ARGS="--growth pv --grow-pct 2 20" SKIP_INPAINT=1 \
  sb "$GEN" slurm/04_simulate_evaluate.sbatch)
# 6. paired realism
RC=$(CKPT="$CK" TAG=final1mm sb "$GEN" slurm/07_real_change.sbatch)
# 7. new-lesion segmentation (18 runs)
ND=$(CKPT="$CK" sb "$GEN" slurm/05b_newlesion_diffusion.sbatch)
for a in real heuristic carvemix real25 real25_heuristic real25_carvemix; do
  J+=($(ARM=$a sb "$(dep "$NC")" slurm/06_newlesion_train.sbatch)); done
for s in 1 2; do for a in real real25 real25_heuristic real25_carvemix; do
  J+=($(ARM=$a SEED=$s sb "$(dep "$NC")" slurm/06_newlesion_train.sbatch)); done; done
J+=($(ARM=diffusion sb "$(dep "$ND")" slurm/06_newlesion_train.sbatch))
for s in 0 1 2; do J+=($(ARM=real25_diffusion SEED=$s sb "$(dep "$ND")" slurm/06_newlesion_train.sbatch)); done
# 8. multi-site fine-tuning (3 arms, +40k steps) and their evaluation
for arm in control multisite augment; do
  F=$(ARM=$arm START="$CK" sb "$(dep "$T2" "$MP")" slurm/12_finetune_multisite.sbatch)
  J+=($(CKPT="$RUNS/inpaint3d_ft_$arm/last.pt" TAG=ft_$arm sb "$(dep "$F")" slurm/13_eval_multisite.sbatch))
done
# 9. cross-sectional segmentation (15 runs)
XC=$(sb "$(dep "$NC" "$MP")" slurm/14_crosssec_cases.sbatch)
XD=$(CKPT="$CK" sb "$(dep "$XC" "$ND")" slurm/15_crosssec_diffusion.sbatch)
for s in 0 1 2; do
  for a in real real25 real25_heuristic real25_carvemix; do
    J+=($(ARM=$a SEED=$s sb "$(dep "$XC")" slurm/16_crosssec_train.sbatch)); done
  J+=($(ARM=real25_diffusion SEED=$s sb "$(dep "$XD")" slurm/16_crosssec_train.sbatch))
done
echo "prepare $P | train $T1 $T2 | cases $NC | multisite prep $MP | sims $S05 $S01 $SPV"
echo "real change $RC | new-lesion diffusion $ND | cross-sec $XC $XD"
echo "other: ${J[*]}"
