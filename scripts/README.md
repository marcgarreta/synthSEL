# scripts/

Command-line entry points, one per step of an experiment. The reusable code lives in
`src/synthsel/`; a script only reads arguments, calls the library and writes results.

Run every script from the repository root, for example:

```bash
uv run python -I scripts/data/prepare_imaginem.py --help
uv run --extra dl python -I scripts/training/train_inpainting.py --config configs/inpaint3d.yaml
```

The docstring at the top of each script explains what it does and gives example commands.
`--extra dl` is needed for scripts that use PyTorch, `--extra viz` for figures.

The folders follow the order of the work: prepare the data, synthesise lesions, train,
evaluate, then make the figures and tables of the thesis.

## data/: download checks and preprocessing

| Script | What it does |
|---|---|
| `prepare_imaginem.py` | Cache ImaginEM pairs for training (z-scored, brain-cropped, float16) and write the splits. |
| `prepare_scans.py` | Cache single-scan datasets (Open MS, MSLesSeg, ISBI 2015, LEMON) in the ImaginEM pair format. |
| `prepare_filling_sets.py` | Build the lesion-filling test cases that have an exact lesion-free reference. |
| `preprocess_openms_cross.py` | Preprocess one Open MS cross-sectional patient (FLAIR only), with before/after figures. |
| `setup_external_fillers.sh` | Install FSL lesion filling and FastSurfer-LIT, the external filling baselines. |
| `audit_datasets.py` | Header metadata, lesion statistics and rater agreement of the raw datasets. |
| `explore_datasets.py` | Per-patient lesion statistics of MSSEG-2, Open MS and ImaginEM. |
| `check_label_timepoint.py` | Which time point the ImaginEM lesion masks fit: baseline, follow-up or both. |
| `compare_brain_masks.py` | Compare a skull-stripping mask (e.g. HD-BET) with the Open MS brain mask. |
| `compare_n4_mni.py` | Compare the pilot FLAIR (before and after N4) with the Open MS `MNI/` FLAIR. |

## synthesis/: synthetic lesions and training cases

| Script | What it does |
|---|---|
| `simulate_followup.py` | Synthetic follow-ups with known per-lesion change from real ImaginEM baselines. |
| `make_newlesion_cases.py` | New-lesion segmentation cases (FLAIR t0, FLAIR t1, label) from real or synthetic data. |
| `make_crosssec_cases.py` | Cross-sectional segmentation cases (one FLAIR, all lesions labelled). |
| `copy_paste_imaginem.py` | Copy-paste (CarveMix-style) lesion synthesis on ImaginEM baseline FLAIR. |

## training/

| Script | What it does |
|---|---|
| `train_inpainting.py` | Train the 3D mask-conditioned diffusion inpainting model (the synthSEL model). |
| `train_newlesion.py` | Train a new-lesion segmentation U-Net on one arm (real, synthetic, or both). |
| `train_temporal.py` | Fine-tune the inpainting model with the previous visit as an extra input. |

## evaluation/

| Script | What it does |
|---|---|
| `evaluate_inpainting.py` | Inpainting accuracy on held-out patients against simple baselines. |
| `evaluate_followup.py` | Simulated follow-ups: inserted change against measured change, and lesion realism. |
| `evaluate_real_change.py` | Render the real change of a pair and compare it with the real follow-up. |
| `evaluate_newlesion.py` | Test a new-lesion model on real cases (ImaginEM test, MSSEG-2). |
| `evaluate_insertion.py` | Realism of lesions inserted into healthy LEMON brains against real new lesions. |
| `evaluate_mask_fidelity.py` | Run a segmenter trained on real scans on the synthetic scans. |
| `evaluate_filling.py` | Lesion filling (FSL, NiftySeg, FastSurfer-LIT, synthSEL) against a lesion-free reference. |
| `evaluate_filling_downstream.py` | Effect of filling on tissue segmentation and on the Jacobian between visits. |
| `analyse_coherence.py` | 3D coherence of repainted regions along each axis. |
| `compare_inpainting_runs.py` | Paired comparison of two inpainting runs on the same regions. |
| `make_expert_review.py` | Blinded expert review booklet of real against synthetic lesions, and its analysis. |

## msrepaint/: synthesis comparison with CarveMix, as in MSRepaint

The steps are run in order; LST-AI is trained between steps 2 and 4.
Design: `docs/design_msrepaint_synthesis.md`.

| Script | What it does |
|---|---|
| `msr_mni.py` | Step 1: every data set in MNI152 1 mm or in native space. |
| `msr_warp_dictionary.py` | Native space only: warp the lesion dictionary into each healthy subject. |
| `msr_make_arms.py` | Step 2: the synthetic training sets (CarveMix, synthSEL). |
| `msr_isbi_folds.py` | ISBI 2015 one-patient experiment: training and test sets of one fold. |
| `msr_evaluate.py` | Step 4: test a trained LST-AI network (runs in LST-AI's environment). |

## figures/: thesis figures

`plot_*.py` scripts draw one figure each (or one group of figures) from `results/`, the data
caches or a trained checkpoint. `make_methods_figdata.py` computes the data that
`plot_methods_figures.py` draws. `msr_gallery_cases.json` lists the cases drawn by
`plot_msr_gallery.py`. The docstring of each script says which figure it makes.

## tables/: thesis tables

| Script | What it does |
|---|---|
| `make_tables.py` | All LaTeX tables of the Results chapter and appendix, computed from `results/`. |
| `make_extra_tables.py` | Tables of the extra experiments (mask fidelity, filling downstream). |
