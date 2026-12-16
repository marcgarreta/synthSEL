# synthSEL

[![license](https://img.shields.io/badge/license-MIT-c6a925)](LICENSE)
[![python](https://img.shields.io/badge/python-3.14-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![tests](https://img.shields.io/github/actions/workflow/status/marcgarreta/synthSEL/ci.yml?branch=main&label=tests&logo=github)](https://github.com/marcgarreta/synthSEL/actions/workflows/ci.yml)
[![codecov](https://img.shields.io/codecov/c/github/marcgarreta/synthSEL?logo=codecov&label=codecov)](https://codecov.io/gh/marcgarreta/synthSEL)
[![brewing at](https://img.shields.io/badge/brewing%20at-MSc%20Data%20Science%20UOC-2f7fbf)](https://www.uoc.edu)

Synthetic **multiple sclerosis lesions in 3D FLAIR MRI**, with the long-term aim of detecting
**slowly expanding lesions (SEL)**. Code of the master's thesis *"Generació sintètica de lesions
dinàmiques en ressonància magnètica per a la detecció de lesions d'expansió lenta en esclerosi
múltiple"* (MSc Data Science, UOC). Supervisor: Eloy Martinez-Heras.

## The method in short

A 3D diffusion model is trained to **repaint a region of a real scan** (FLAIR + T1), given a mask
of where lesion tissue should be. The same model does three things:

1. **New lesions and growth**: lesion masks are changed with a known amount (new lesions, growing
   rims), and the model paints the changed voxels. This gives synthetic follow-up scans whose
   change is known exactly.
2. **Cross-sectional synthesis**: lesions are added to a scan, healthy or not, to make training
   data for lesion segmentation.
3. **Lesion filling**: lesions are replaced by healthy-looking tissue.

Rule-based rendering and CarveMix are used as baselines; FSL, NiftySeg and FastSurfer-LIT are the
filling baselines.

## Repository layout

```
synthSEL/
├── src/synthsel/        library code (tested)
│   ├── data/            dataset loading, caching and patient-level splits
│   ├── diffusion/       the 3D diffusion model, training patches, inference on whole volumes
│   ├── dynamics/        lesion-mask evolution with known change, rule-based and published renderers
│   ├── synthesis/       CarveMix, copy-paste and dictionary lesion masks
│   ├── segmentation/    U-Net for the downstream lesion segmentation tests
│   ├── evaluation/      realism and change metrics
│   └── plotting.py      slice-drawing helpers
├── scripts/             command-line scripts, one per step (see scripts/README.md)
│   ├── data/  synthesis/  training/  evaluation/  msrepaint/  figures/  tables/
├── configs/             YAML configs of the trained models
├── slurm/               job files for the CESGA FinisTerrae III and CSIC Drago clusters
├── tests/               unit tests on small synthetic volumes (no patient data)
├── docs/                design notes of each experiment, references
└── data/                local only, never committed (see data/README.md)
```

Results (`results/`), figures (`figures/`), checkpoints (`runs/`) and the thesis itself are kept
out of the repository because they are made from patient data.

## Setup

Uses [uv](https://docs.astral.sh/uv/). Python is pinned to 3.14 (`.python-version`) and `uv.lock`
pins every dependency.

```bash
uv sync                      # core + test tools
uv sync --extra dl           # + PyTorch / MONAI (diffusion model, segmentation)
uv sync --extra viz          # + matplotlib (figures)
uv sync --all-extras         # everything
```

## Running an experiment

Every script is run from the repository root and documents its own options and example commands
in its docstring (`--help` prints them too). The main path, on ImaginEM:

```bash
# 1. cache the data (z-score, crop to the brain, patient-level splits)
uv run python -I scripts/data/prepare_imaginem.py

# 2. train the inpainting model
uv run --extra dl python -I scripts/training/train_inpainting.py --config configs/inpaint3d.yaml

# 3. check how well it repaints held-out tissue
uv run --extra dl python -I scripts/evaluation/evaluate_inpainting.py \
    --checkpoint runs/inpaint3d/last.pt --out results/inpainting

# 4. synthetic follow-ups with known change, and their evaluation
uv run --extra dl python -I scripts/synthesis/simulate_followup.py --pairs test \
    --render heuristic diffusion --checkpoint runs/inpaint3d/last.pt
uv run python -I scripts/evaluation/evaluate_followup.py \
    --sim data/synthetic/followup --out results/followup

# 5. thesis tables and figures from results/
uv run python -I scripts/tables/make_tables.py
```

Training and the large evaluations were run on GPU clusters: `slurm/README.md` (CESGA) and
`slurm/drago/README.md` (Drago) list the jobs in order.

## Tests

```bash
make test        # unit tests (tests that need torch are skipped without --extra dl)
make cov         # tests + coverage report
make lint        # ruff
```

Tests use small synthetic volumes, so they run in a few seconds without patient data. GitHub
Actions runs lint and tests on every push.

## Data

The ImaginEM data (IDIBAPS) are confidential and **never committed**: `data/` and all `*.nii*`
files are git-ignored. Public datasets (MSSEG-2, Open MS, ISBI 2015, MSLesSeg, LEMON, BrainWeb)
are also kept out of the repository. See [`data/README.md`](data/README.md) for the expected layout.

## License

[MIT](LICENSE). The licence covers the code only, not any of the data.
