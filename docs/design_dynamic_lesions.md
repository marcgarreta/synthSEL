# Design: 3D synthetic follow-ups with known per-lesion change

Decision of 2026-12-02. It concretises the "model to be chosen" of the M2 method (§1.5) and
answers the research gap stated in the M2 (§2.6): *no method models the growth of pre-existing
lesions or ensures that stable lesions keep the same appearance between time points*.

## Idea

Edit a **real** baseline scan instead of generating a whole new one:

1. **Mask evolution** (`synthsel.dynamics.evolution`): each baseline lesion is assigned a change
   type (stable, concentric growth = SEL-like, shrinkage) and a constant rate in mm per step;
   new lesions appear. The change of every lesion is known exactly. Several steps give >= 3
   time points, the full SEL criterion.
2. **Rendering**: only the voxels whose state changed are repainted, by three renderers on
   the *same* masks (new lesions take the shape of real training-split lesions, `LesionBank`):
   - **heuristic** (`synthsel.dynamics.render`), own training-free rule and lower bound:
     neighbourhood intensity statistics plus smoothed noise, in the spirit of lesion filling
     (Battaglini et al., 2012);
   - **published** (`synthsel.dynamics.published`): CarveMix copy-paste for new lesions
     (Zhang X. et al., 2021) and NiftySeg patch-based filling for shrinkage (Prados et al.,
     2016); growth falls back to the heuristic, since no published method edits a rim;
   - **3D mask-conditioned diffusion inpainting** (`synthsel.diffusion`): LeFusion-style 3D
     patches, MSRepaint-style bidirectional (paint lesion or healthy tissue), trained on
     ImaginEM FLAIR + T1, z-scored (the tutor's choices: 3D patches, z-score, FLAIR).
     Built with MONAI (`DiffusionModelUNet`, spatial_dims=3, 68.6 M parameters;
     `DDPMScheduler`/`DDIMScheduler`, cosine schedule, v-prediction). **Contrast dropout**
     (one of FLAIR/T1 hidden in 30 % of training samples) makes it usable with FLAIR + T1 or
     either alone.

Why pixel space and not latent diffusion (MAISI, BrLP): latent models compress about 4x per
axis, so a 3-4 mm lesion or a 1 mm rim of growth (the SEL signal) falls below one latent voxel.
Editing small regions of a real scan in 3D patches keeps the native ~0.9 mm resolution.

## Data roles

| Dataset | Role | Why |
|---|---|---|
| ImaginEM (351 pairs, 3D FLAIR + T1, all lesions labelled) | Training (70 % of patients), validation, test | Largest, 3D, both contrasts, complete masks |
| MSLesSeg (T1, T2, FLAIR; all lesions per time point; several scanners) | External test of realism and change recovery | Domain shift; complete masks |
| Open MS cross-sectional (30 patients, all lesions) | External test, single centre | Complete masks |
| MSSEG-2 (FLAIR, new lesions only) | Downstream new-lesion detection test only | Pre-existing lesions are unlabelled, so unusable for training the generator |
3. **Evaluation** (`synthsel.evaluation.longitudinal`): known change against change measured on
   the images (threshold and Jacobian of a demons registration), enlarging-lesion detection
   (sensitivity, specificity, kappa), realism of new lesions against real ImaginEM new lesions
   (label 2), and inpainting accuracy on held-out patients.

Everything outside the changed voxels is copied from the previous time point, so stable lesions
and tissue are identical over time by construction.

## Block diagram

```
ImaginEM (173 patients, 351 pairs, FLAIR+T1, labels 1=pre-existing 2=new)
  │  prepare_imaginem.py: z-score, brain crop, float16 cache, patient-level split 70/10/20
  ▼
┌──────────────────────────── training (train split) ────────────────────────────┐
│ InpaintPatches: 96³ patches; regions = whole lesion | lesion rim | healthy blob │
│ UNet3D + v-prediction diffusion; input [x_t, image with R blanked, R, L]        │
└──────────────────────────────────────┬──────────────────────────────────────────┘
                                       │ checkpoint
real baseline (test split) ─► evolution: grow / shrink / new / stable, steps t1..t3
                                       │ masks + known change (changes.json)
                    ┌──────────────────┴──────────────────┐
             heuristic render                    diffusion inpainting (DDIM)
                    └──────────────────┬──────────────────┘
                                       ▼
          evaluation: known vs measured change (threshold, Jacobian) · detection κ
                      realism vs real new lesions · inpainting MAE/PSNR/SSIM
```

## Specifications

| Id | Specification | Verified by |
|---|---|---|
| S1 | Inputs: ImaginEM 3D FLAIR + T1, z-scored inside the brain, split by patient | `prepare_imaginem.py`, `test_split_by_patient_has_no_leak` |
| S2 | Every synthetic change is known exactly per lesion (volume before/after, type, rate) | `test_evolution_known_change_is_exact` |
| S3 | Voxels outside the changed region are identical to the previous time point | `test_render_keeps_unchanged_voxels`, `test_sample_keeps_outside_region`, `test_inpaint_regions_only_touches_region` |
| S4 | Growth is concentric in mm (anisotropic voxels), monotonic over >= 3 steps; lesions never merge | `test_grow_*`, `test_lesions_never_merge` |
| S5 | The inserted change is recoverable from the images (slope near 1, high correlation, kappa) | `evaluate_followup.py` |
| S6 | Synthetic lesions match real new lesions in contrast, texture and edge (KS, Wasserstein) | `evaluate_followup.py` |
| S7 | The diffusion model beats a naive fill on held-out patients (MAE, PSNR, SSIM in the region) | `evaluate_inpainting.py` |
| S8 | Runs on one A100 (40 or 80 GB) within the CESGA walltimes, resumable | `slurm/`, `train_inpainting.py` (resume, atomic checkpoints) |
| S9 | Synthetic follow-ups are useful: a segmenter trained on them finds real new lesions, and adding them to scarce real data helps | `train_newlesion.py`, `evaluate_newlesion.py` |

## Downstream test: new-lesion segmentation (S9)

The tutor's set-up (FLAIR as input, the gold-standard mask as label), applied to the
longitudinal task that real data can score: **new lesions** (ImaginEM label 2 and MSSEG-2 are
labelled; enlarging lesions are not labelled anywhere).

- **Task**: input = baseline FLAIR + follow-up FLAIR (z-scored), output = new-lesion mask.
  MONAI `BasicUNet` (3D, 96³ patches, Dice + CE), `synthsel.segmentation.newlesion`.
- **Synthetic training cases**: the 241 training baselines, one evolution step with **new
  lesions only** (1-7 per pair, real training pairs have median 3, IQR 1-7), shaped like real
  training-split lesions. Growth and shrinkage are left out because their realistic rate is
  still open. The masks are identical for the three renderers (heuristic, CarveMix, diffusion),
  so any difference comes from how the lesions are painted.
- **Scan-to-scan variation** (`rescan_augment`): a synthetic follow-up equals its baseline
  outside the new lesions, while two real scans differ (mean |t1 - t0| outside lesions about
  0.35 z-units in ImaginEM). Every training patch, real or synthetic, gets independent
  intensity scale/offset, bias field, slight blur and noise per time point and a shift of up
  to 1 voxel of the follow-up, which brings synthetic pairs to about 0.30-0.34.
- **Arms** (same steps, last checkpoint, no selection on real data): `real` (241 real pairs,
  reference); `heuristic`, `carvemix`, `diffusion` (synthetic only); `real25` (25 % of the real
  patients) and `real25_<renderer>` (25 % real + all synthetic of that renderer).
- **Test** (real only): ImaginEM test split (77 pairs) and MSSEG-2 (40 patients, other scanners;
  HD-BET brain masks, resampled to 1 mm). Voxel Dice and lesion-wise sensitivity, precision,
  F1 and false positives per case, as in MSSEG-2.
- **Reading**: synthetic-only vs `real` says whether the synthetic data alone is realistic
  enough; `real25_<renderer>` vs `real25` says whether it helps when real labels are scarce;
  diffusion vs heuristic/CarveMix compares the renderers on a task, not only on image metrics.

## Relation to the literature

| Work | What is reused | What differs here |
|---|---|---|
| TimeLesSeg (tutor) | FLM change types and proportions | forward in time, growth in mm, realistic images (not domain randomisation) |
| LeFusion | 3D patch, lesion-focused, background-preserving diffusion | MS, two contrasts, bidirectional (healthy fill) |
| MSRepaint | bidirectional repaint, simulated evolution | 3D patches; quantitative evaluation on many subjects instead of one visual case |
| Long-MS-Diff | follow-up conditioned on baseline | 3D; growth of pre-existing lesions, not only new ones |
| CarveMix / copy-paste | static baseline (T3) | — |

## References for the baselines

- Battaglini, M., Jenkinson, M., & De Stefano, N. (2012). Evaluating and reducing the impact of
  white matter lesions on brain volume measurements. *Human Brain Mapping*, 33(9), 2062-2071.
- Prados, F., Cardoso, M. J., Kanber, B., Ciccarelli, O., Kapoor, R., Gandini Wheeler-Kingshott,
  C. A. M., & Ourselin, S. (2016). A multi-time-point modality-agnostic patch-based method for
  lesion filling in multiple sclerosis. *NeuroImage*, 139, 376-384.
  https://doi.org/10.1016/j.neuroimage.2016.06.053
- Zhang, X., Liu, C., Ou, N., Zeng, X., Xiong, X., Yu, Y., Liu, Z., & Ye, C. (2021). CarveMix: A
  simple data augmentation method for brain lesion segmentation. *MICCAI 2021*, LNCS 12901,
  196-205 (pages to check against Springer). arXiv:2108.06883

## Known limitations

- ImaginEM labels new lesions but not enlarging ones, so realism of *growth* is judged through
  the Jacobian and visually, not against labelled real SELs (none exist publicly).
- No atrophy or scanner change between time points (out of scope in the M2).
- The CSF exclusion is a T1 percentile heuristic, not a segmentation.
