# Lesion synthesis vs CarveMix, as in MSRepaint (Sec. 3.3)

Goal: compare synthSEL's lesion synthesis with CarveMix in the setting MSRepaint (Zhang J. et
al., 2025, arXiv 2510.02063) uses: a segmenter is trained on each synthetic dataset alone and
tested out of domain. Started 2026-12-11.

## Design

| | MSRepaint | Here |
|---|---|---|
| Base set | ISBI 2015 training (21 sessions, 5 patients) | Same (rater-1 masks) |
| Segmenter | UNISELF (inference-only code, so not retrainable) | **LST-AI's network and training code** (3D U-Net, FLAIR + T1, from scratch), same budget for every arm: 30k iterations x batch 2 |
| Arm 1 | ISBI | ISBI |
| Arm 2 | CarveMix on ISBI, 1,000 images (200 per patient's space) | Official CarveMix algorithm (`synthsel.synthesis.carvemix`), 1,000 images |
| Arm 3 | MSRepaint with the CarveMix masks | synthSEL with the same CarveMix masks: R = carved region, L = CarveMix label |
| Arm 4 | MSRepaint with lesion dictionaries (4,047 private sessions, 5 healthy spaces) | synthSEL with lesion dictionaries: ImaginEM + MSLesSeg training masks, 5 healthy LEMON brains |
| Space | Deformable registration to each healthy subject | FSL MNI152 1 mm (affine), padded to 192 x 224 x 192 |
| Tests | UMCL (= Open MS), MICCAI 2016 | Open MS, MSLesSeg test, ImaginEM test (follow-up) |
| Metrics | Dice, precision, sensitivity, V-F1, L-TPR, L-FPR, L-F1; Wilcoxon | Same (V-F1 = Dice for binary masks); 3 seeds, paired Wilcoxon per case |

Lesion-dictionary sampling follows MSRepaint Sec. 2.8.2: 8 random dictionary scans, 1/8 of
the lesions of each, united; lesions mostly outside the brain or in CSF (FLAIR z < -1) are
dropped, since the masks are placed by affine MNI alignment, not by deformable registration.

## Steps (CESGA)

| # | Script | Job |
|---|---|---|
| 1 | `scripts/msrepaint/msr_mni.py` (every set to MNI), `scripts/msrepaint/msr_make_arms.py carvemix` | `slurm/20_msr_prepare.sbatch` (CPU) |
| 2 | `scripts/msrepaint/msr_make_arms.py synth_carve / synth_dict` (1 mm synthSEL checkpoint) | `slurm/21_msr_render.sbatch` (GPU array) |
| 3 | LST-AI `lst_training.train`, then `scripts/msrepaint/msr_evaluate.py` | `slurm/22_msr_train.sbatch` (GPU, ARM x SEED) |

## Caveats

- ISBI's licence restricts the data to preparing challenge entries; the user decided on
  2026-12-11 to use it as the training base, as MSRepaint, CarveMix and UNISELF do. Confirm
  with the tutor before publishing.
- The segmenter is LST-AI's architecture, not UNISELF, so absolute numbers differ from
  MSRepaint's; the comparison between arms is what transfers.
- No MICCAI 2016 test set (needs a data request).
- Not yet done: reference rows with off-the-shelf models (pretrained LST-AI, UNISELF, SAMSEG).
