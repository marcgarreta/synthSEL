# data/

Nothing in this folder is committed (see `.gitignore`). IDIBAPS patient data must stay local.

| Folder | Content |
|---|---|
| `raw/` | Original data as received (IDIBAPS, or public sets such as MSSEG-2 / ISBI 2015 while access is pending) |
| `raw/imaginem_longitudinal/` | ImaginEM, 173 patients, 351 baseline/follow-up pairs; FLAIR, T1, mask 1 = pre-existing, 2 = new lesion (delivered as `NEW_LESIONS_IMAGINEM`) |
| `raw/msseg2_longitudinal/` | MSSEG-2 training set, 40 patients, v2 masks, plus `scanners.csv` (delivered in `NEW_LESIONS_VAL/msseg2_dataset`) |
| `raw/openms_longitudinal/` | Open MS longitudinal, 20 patients, change masks, plus `demographics.csv` (delivered in `NEW_LESIONS_VAL/muschellij2_dataset`) |
| `raw/openms_cross_sectional/` | Open MS cross-sectional, 30 patients, all lesions masked (`raw/`, `coregistered/`, `coregistered_resampled/`, `MNI/`) |
| `interim/` | Intermediate steps: registration, skull stripping, bias-field correction |
| `processed/` | Model-ready volumes per subject: `sub-XXX/flair.nii.gz`, `wm_mask.nii.gz`, `lesion_mask.nii.gz` |
| `synthetic/` | Generated outputs, one subfolder per experiment name |
