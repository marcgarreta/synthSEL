#!/bin/bash
# Install the original FSL lesion filling and FastSurfer-LIT as external baselines (T1w).
# Run once, on the machine that will evaluate them (LIT needs a GPU for a practical run time).
#   bash scripts/data/setup_external_fillers.sh            # FSL tools + neuroLIT
#   FSL=0 bash scripts/data/setup_external_fillers.sh      # only neuroLIT (e.g. on CESGA)
#   LIT=0 bash scripts/data/setup_external_fillers.sh      # only FSL (e.g. on a Mac without GPU)
# NiftySeg (seg_FillLesions) is built by slurm/00b_build_niftyseg.sh.
# Licences: FSL is free for non-commercial research (https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html);
# neuroLIT is Apache-2.0 (weights ~700 MB, downloaded once by lit-download-models).
set -eo pipefail
OPT="${OPT:-$HOME/opt}"
mkdir -p "$OPT"

if [[ "${FSL:-1}" != "0" ]]; then
  # Only the FSL conda packages needed, not the 10 GB suite: fsl-lesions (lesion_filling),
  # fsl-fast4 (fast), fsl-flirt (rigid T1 -> FLAIR registration of LEMON) and their
  # dependencies, from FSL's own conda channel.
  MM="$OPT/micromamba-bin/bin/micromamba"
  if [[ ! -x "$MM" ]]; then
    mkdir -p "$OPT/micromamba-bin"
    case "$(uname -s)-$(uname -m)" in
      Darwin-arm64) plat=osx-arm64 ;; Darwin-x86_64) plat=osx-64 ;; Linux-x86_64) plat=linux-64 ;;
      *) echo "unsupported platform"; exit 1 ;;
    esac
    curl -L "https://micro.mamba.pm/api/micromamba/$plat/latest" | tar -xj -C "$OPT/micromamba-bin" bin/micromamba
  fi
  "$MM" create -y -p "$OPT/fsl" \
      -c https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public -c conda-forge \
      fsl-lesions fsl-fast4 fsl-flirt
  echo "FSL: $OPT/fsl/bin/lesion_filling  $OPT/fsl/bin/fast"
fi

[[ "${LIT:-1}" == "0" ]] && exit 0
# neuroLIT in its own virtual environment (kept apart from the project environment)
if [[ ! -d "$OPT/lit-venv" ]]; then
  python3 -m venv "$OPT/lit-venv"
fi
"$OPT/lit-venv/bin/pip" install --upgrade pip
"$OPT/lit-venv/bin/pip" install neurolit==0.7.1
"$OPT/lit-venv/bin/lit-download-models"
echo "LIT: $OPT/lit-venv/bin/lit-inpainting (neurolit 0.7.1)"
