#!/bin/bash
#SBATCH -J synthsel-msr-cmh
#SBATCH -p short
#SBATCH --qos=short
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Arm carvemix_h on its own, for runs whose 20_msr_prepare.sbatch predates it: the CarveMix
# cases of arm carvemix (same plan, regions and labels), with every donor contrast mapped onto
# the target's brain mean and SD before the paste (scripts/msrepaint/msr_make_arms.py --harmonise).
#   SPACE=mni    sbatch slurm/23_msr_carvemix_h.sbatch
#   SPACE=native sbatch --dependency=afterok:<prepare job> slurm/23_msr_carvemix_h.sbatch
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
set -eo pipefail
MSR="${MSR:-$LUSTRE/msr}"
SPACE="${SPACE:-mni}"
if [[ "$SPACE" == native ]]; then DIR="$MSR/native"; ARMS="$MSR/arms_native"
else DIR="$MSR/mni"; ARMS="$MSR/arms"; fi
uv run python -I scripts/msrepaint/msr_make_arms.py carvemix --harmonise --isbi "$DIR/isbi" --out "$ARMS"
echo "carvemix_h ($SPACE): $(ls "$ARMS/carvemix_h" | wc -l) cases"
