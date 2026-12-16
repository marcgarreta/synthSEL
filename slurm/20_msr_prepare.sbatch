#!/bin/bash
#SBATCH -J synthsel-msr-prep
#SBATCH -p medium
#SBATCH --qos=medium
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
# MSRepaint-style synthesis comparison, step 1 (CPU; docs/design_msrepaint_synthesis.md):
# every set in MNI152 1 mm (scripts/msrepaint/msr_mni.py, FSL flirt), then CarveMix on ISBI (arm 2).
# SPACE=native: every set in its own space, dictionary warped into each LEMON subject (fnirt).
# Needs FSL with fsl-data_standard in ~/opt/fsl, ISBI 2015 training zip in $LUSTRE/isbi2015/raw,
# LEMON raw in $LUSTRE/lemon/raw/MRI_Raw and HD-BET masks in $LUSTRE/lemon_hdbet.
source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"
set -eo pipefail
export FSLDIR="${FSLDIR:-$HOME/opt/fsl}" PATH="$HOME/opt/fsl/bin:$PATH" FSLOUTPUTTYPE=NIFTI_GZ
MSR="${MSR:-$LUSTRE/msr}"; MNI="$MSR/mni"
SPACE="${SPACE:-mni}"  # mni, or native (MSRepaint's setting; needs the mni dictionary sets)
ISBI_RAW="$LUSTRE/isbi2015/raw"
[[ -d "$ISBI_RAW/training/training01" ]] || unzip -q -o "$ISBI_RAW/training_final_v4.zip" -d "$ISBI_RAW"
# ImaginEM splits: those of the native cache (same pairs at every resolution)
SPLITS="${SPLITS:-$LUSTRE/imaginem_cache/splits.json}"
if [[ "$SPACE" == native ]]; then
  DIR="$MSR/native"; ARMS="$MSR/arms_native"
else
  DIR="$MNI"; ARMS="$MSR/arms"
fi
prep() { uv run python -I scripts/msrepaint/msr_mni.py "$@" --space "$SPACE" --out "$DIR" --workers 30; }
prep isbi --raw "$ISBI_RAW/training"
prep mslesseg_test --raw "$LUSTRE/mslesseg/raw/MSLesSeg Dataset"
prep openms --raw "$LUSTRE/openms_cross_raw"
prep lemon --raw "$LUSTRE/lemon/raw/MRI_Raw" --subjects configs/msr_lemon_spaces.txt \
  --masks "$LUSTRE/lemon_hdbet"
prep imaginem_test --raw "$DATA_ROOT" --splits "$SPLITS"
if [[ "$SPACE" == native ]]; then
  # dictionary masks stay in MNI and are warped into each LEMON subject (as MSRepaint)
  uv run python -I scripts/msrepaint/msr_warp_dictionary.py --lemon "$DIR/lemon" \
    --dictionary "$MNI/imaginem_train" "$MNI/mslesseg_train" --out "$DIR/dictionary" \
    --spaces 5 --workers 5
else
  prep mslesseg_train --raw "$LUSTRE/mslesseg/raw/MSLesSeg Dataset"
  prep imaginem_train --raw "$DATA_ROOT" --splits "$SPLITS"
fi
# arm 2: official CarveMix on ISBI, 200 cases per ISBI patient
uv run python -I scripts/msrepaint/msr_make_arms.py carvemix --isbi "$DIR/isbi" --out "$ARMS" \
  --per-space "${PER_SPACE:-200}"
# arm carvemix_h: the same cases, donor mapped onto the target's intensity scale first
uv run python -I scripts/msrepaint/msr_make_arms.py carvemix --harmonise --isbi "$DIR/isbi" --out "$ARMS"
echo "prepared ($SPACE): $(ls "$ARMS/carvemix" | wc -l) CarveMix cases, $(ls "$ARMS/carvemix_h" | wc -l) harmonised"
