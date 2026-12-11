#!/bin/bash
# Run on the Mac, from the repository root: copy data sets to Drago ($HOME/data there).
# CESGA and Drago cannot reach each other, so CESGA data stream CESGA -> Mac -> Drago (tar over
# ssh, nothing written on the Mac). After each copy the file counts are compared.
#
#   bash slurm/drago/sync_data.sh code                 # the code (no data), any time
#   bash slurm/drago/sync_data.sh mslesseg openms brainweb lemon_train   # public data
#   PATIENT_DATA_OK=1 bash slurm/drago/sync_data.sh imaginem lemon_filling   # see below
#
# Patient-derived data (ImaginEM cache; the LEMON filling cases, which carry ImaginEM lesion
# masks registered into LEMON brains) are copied only with PATIENT_DATA_OK=1, i.e. after the
# permission to store them on Drago (docs/plan_drago_2026-12-11.md, decision D1).
set -eo pipefail
cd "$(dirname "$0")/../.."
CESGA=ft3.cesga.es
CESGA_LUSTRE=/mnt/lustre/scratch/nlsas/home/csic/les/mga
DRAGO=mgarreta@drago.csic.es
quiet() { grep -v -E "post-quantum|store now, decrypt later|server may need to be upgraded" || true; }

copy_cesga() {  # <name in $CESGA_LUSTRE> -> ~/data/<name> on Drago
  ssh -o BatchMode=yes "$CESGA" "tar -C $CESGA_LUSTRE -cf - $1" 2> >(quiet >&2) \
    | ssh -o BatchMode=yes "$DRAGO" "mkdir -p data && tar -C data -xf -" 2> >(quiet >&2)
  a=$(ssh -o BatchMode=yes "$CESGA" "find $CESGA_LUSTRE/$1 -type f | wc -l" 2> >(quiet >&2))
  b=$(ssh -o BatchMode=yes "$DRAGO" "find data/$1 -type f | wc -l" 2> >(quiet >&2))
  [[ "$a" == "$b" ]] || { echo "ERROR $1: $a files on CESGA, $b on Drago"; exit 1; }
  echo "$1: $b files copied"
}

copy_local() {  # <local folder> <destination under ~/data on Drago>
  ssh -o BatchMode=yes "$DRAGO" "mkdir -p data/$(dirname "$2")" 2> >(quiet >&2)
  rsync -a --checksum "$1/" "$DRAGO:data/$2/" 2> >(quiet >&2)
  echo "$1 -> data/$2"
}

patient() {
  [[ "${PATIENT_DATA_OK:-0}" == 1 ]] || {
    echo "refusing to copy $1: patient-derived data need PATIENT_DATA_OK=1 (plan, decision D1)"
    exit 1; }
}

for item in "$@"; do
  case "$item" in
    code) rsync -rc --exclude __pycache__ scripts src slurm configs tests pyproject.toml \
            uv.lock .python-version README.md LICENSE "$DRAGO:synthSEL/" 2> >(quiet >&2)
          echo "code synced" ;;
    mslesseg) copy_cesga mslesseg_cache ;;
    openms) copy_cesga openms_cross_cache ;;
    brainweb) copy_local data/interim/filling/brainweb filling/brainweb ;;
    # healthy LEMON training subjects (prepare_scans.py lemon --split train, filling test
    # subjects excluded); public data, no lesion masks
    lemon_train) copy_local data/interim/lemon_train_cache lemon_train_cache ;;
    imaginem) patient imaginem; copy_cesga imaginem_cache_1mm ;;
    lemon_filling) patient lemon_filling; copy_local data/interim/filling/lemon filling/lemon ;;
    *) echo "unknown item $item"; exit 1 ;;
  esac
done
