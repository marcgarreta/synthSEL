# Cross-sectional downstream test (plan, 7 December 2026)

Secondary experiment for the final thesis (M4, 27/12), not for the M3. It evaluates the renderers
in the setting every insertion paper uses (CarveMix, Salem et al., Basaran et al., LeFusion,
MSRepaint): **augment scarce labelled scans with synthetic lesions, train a cross-sectional
lesion segmenter, test it on real scans**. The longitudinal new-lesion test
(`design_dynamic_lesions.md`, "Downstream test") stays the main downstream result.

## Question

When real labelled scans are scarce (25 % of the training patients), does adding the same scans
with extra synthetic lesions improve the segmentation of **all lesions in a single real scan**,
and does the renderer matter (heuristic, CarveMix, diffusion)?

## Design

| Element | Choice | Why |
|---|---|---|
| Task | Segment all lesions in one FLAIR scan | Same task as the cross-sectional insertion papers |
| Input | FLAIR only (1 channel) | The existing synthetic cases are FLAIR; same input as MSSEG-2 and TimeLesSeg; Open MS has it |
| Network and training | MONAI `BasicUNet` (1 input channel), Dice + CE, AdamW, 20,000 steps, last checkpoint | Identical to the new-lesion test, so only the data differ |
| Augmentation | The intensity part of `rescan_augment` (scale, offset, bias field, blur, noise, flips), no shift | Same for every arm; the shift only makes sense between two time points |
| Real cases | ImaginEM, one scan per pair, with all its lesions labelled (step 0 decides which time point) | |
| Synthetic cases | The same **real25** scans with 1-7 extra new lesions; label = real lesions + inserted lesions | Classic augmentation of the labelled set |
| Test sets | ImaginEM test split (77 scans), **Open MS cross-sectional** (30 patients, 3 T Siemens, consensus of 3 raters) | In-domain and external |
| Metrics | Voxel Dice per case; lesion-wise sensitivity, precision, F1 and false positives (existing `lesion_metrics`); also by lesion size | Same as MSRepaint (lesion-wise F1) and the MSSEG challenges |

### Arms

| Arm | Training cases | Purpose |
|---|---|---|
| `xs_real` | All real training scans (241) | Upper reference |
| `xs_real25` | Real scans of 25 % of the patients (54) | Low-data reference |
| `xs_real25_heuristic` | `xs_real25` + its synthetic variants, heuristic renderer | Training-free renderer |
| `xs_real25_carvemix` | same, CarveMix | Published copy-paste baseline |
| `xs_real25_diffusion` | same, diffusion model | This work |

3 training seeds per arm (15 runs), reported as mean ± SD, with a 95 % paired bootstrap interval
of each gain over `xs_real25`, as in the new-lesion test.

### Avoiding label leakage (important)

In the new-lesion test the synthetic cases needed no real labels (their label is only the
inserted lesions), so they could use all 241 training baselines. Here the label of a synthetic
case **includes the real lesions of the scan**, so synthetic cases built on scans outside the
25 % would use annotations that `xs_real25` does not have. The synthetic cases are therefore built
**only from the `xs_real25` scans**, as several variants per scan (different inserted lesions),
which is how CarveMix and MSRepaint augment a labelled set.

- **25 % subset fixed** (subset seed 0) for all arms; the 3 seeds change only network
  initialisation and sampling. (The new-lesion test also changed the subset with the seed; here
  that would need new diffusion variants per subset.) State this as a limitation.
- **4 variants per scan** (54 × 4 = 216 synthetic cases, about the size of the full real set):
  variant 0 is the existing synthetic case of that pair (seed 0); variants 1-3 are new seeds.

## Steps

| # | Step | Where | Cost |
|---|---|---|---|
| 0 ✓ | **Check which time point the ImaginEM lesion masks match.** `seg` is one map per pair (1 = pre-existing, 2 = new). Default: follow-up FLAIR with `seg > 0`; alternative: baseline with `seg == 1`. Check on a few pairs that the mask borders fit the FLAIR of that time point (overlay figure, and FLAIR contrast inside the mask at t0 vs t1) | Mac | 1 h |
| 1 | **Code** (with unit tests): `build_unet(in_channels)`; a 1-channel path in the augmentation (no shift); lesion centres stored under a neutral key (`lesions`) so the patch sampler works for both tasks; `--subset-seed` in `train_newlesion.py`, separate from the training seed | Mac | 0.5 day |
| 2 | `scripts/synthesis/make_crosssec_cases.py` with three sources: `real` (ImaginEM split → 1-channel cases), `synth` (synthetic FLAIR of an existing new-lesion case + label = cached real lesions ∪ inserted lesions, restricted to the real25 patients), `openms` (`coregistered_resampled/`: z-score inside `brainmask.nii.gz`, crop to the brain, `consensus_gt` as label; already 1 mm) | Mac | 0.5 day |
| 3 | Real and Open MS cases; synthetic variant 0 for heuristic, CarveMix, diffusion (from `$LUSTRE/newlesion/synth_*`) | CESGA CPU | ~15 min |
| 4 | Synthetic variants 1-3: `make_newlesion_cases.py synth --seed 1..3` limited to the 54 real25 pairs, three renderers | CESGA GPU (diffusion), CPU (others) | ~2 GPU-h |
| 5 | Train + evaluate 5 arms × 3 seeds with a `slurm/10_crosssec_train.sbatch` (copy of 06 with the `xs_*` arms) | CESGA GPU | 15 × ~35 min, queued by the group GPU limit |
| 6 | Tables (as Table 4.9/4.10), short Results subsection, specification S9 updated | Mac | 0.5 day |

## Step 0 result (7 December 2026): the masks fit the follow-up

`scripts/data/check_label_timepoint.py` on 30 training pairs (per-pair values in
`docs/T2/label_timepoint.csv`); FLAIR z-scored in the brain, ring = 2 voxels around the mask:

| Label | Measure | Baseline | Follow-up | Wilcoxon p |
|---|---|---|---|---|
| 1 (pre-existing) | contrast mask vs ring | 0.88 | 0.95 | 0.0015 |
| 1 | AUC mask vs ring | 0.89 | 0.92 | 8·10⁻⁸ |
| 1 | edge (outer mask layer vs ring) | 0.69 | 0.81 | 1·10⁻⁵ |
| 2 (new) | contrast / AUC | 0.11 / 0.58 | 0.83 / 0.90 | 2·10⁻⁹ |

Pre-existing lesions fit both scans well, but better at follow-up, mainly at the border: the outer
layer of the mask is dimmer at baseline, as expected if the masks were drawn on the follow-up and
some lesions grew. New lesions are absent at baseline, as they should be.

**Decision:** cross-sectional cases use the **follow-up FLAIR with `seg > 0`** (all lesions).

**Consequence for the main pipeline (to state as a limitation):** the simulator takes the
baseline lesions as `seg == 1`, so baseline lesion masks are probably slightly larger than the
lesions visible at baseline (by part of a voxel at the border). This affects every renderer in the
same way and mostly the "stable" lesions, which are never repainted; it does not change the known
inserted change, which is measured from the masks.

## Timeline

| Date | Work |
|---|---|
| 15/12 | M3 submitted |
| 15-16/12 | Steps 0-2 (code, tests, cases script) |
| 16-17/12 | Steps 3-4 on CESGA |
| 17-19/12 | Step 5 (training) |
| 19-20/12 | Step 6 (analysis, text) |
| 27/12 | Final thesis |

## Expected reading

- `xs_real25_*` vs `xs_real25`: does augmentation with synthetic lesions help a cross-sectional
  segmenter when labels are scarce? Compare with the published claims: MSRepaint reports higher
  lesion-wise F1 than CarveMix and the original ISBI data; Basaran et al. (2022) report mixed
  effects at small data sizes.
- Renderer ranking in the setting where CarveMix was designed. The synthetic new lesions are
  smaller and less bright than real ones (Table 4.3, Section 4.4.4), so a small effect, or none,
  is a plausible outcome and still reportable.
- Open MS (another scanner, 3 T Siemens, consensus labels) tests generalisation, as MSSEG-2 does
  in the new-lesion test.

## Risks

- **Label time point (step 0):** if the masks fit neither time point well, use the follow-up and
  state it.
- **Open MS lesion size:** median lesion 19-26 mm³ in the inspected patients, many very small
  lesions; report lesion-wise metrics by size so that small-lesion misses are visible.
- **GPU queue:** the group limit (`AssocGrpGRES`) can delay starts by hours; submit all arms at
  once.
- **Scope:** if time runs short, drop to 1 seed per arm and say so.

## Limitations to state

- Fixed 25 % subset (variance from the choice of patients not measured).
- FLAIR only.
- One external test set (Open MS); MSLesSeg, ISBI and MSSEG-1 not used.
- Same simple network for all arms (no nnU-Net), as in the new-lesion test.
