# data/

Nothing in this folder is committed (see `.gitignore`). IDIBAPS patient data must stay local.
The scripts expect this layout by default; every path can also be given on the command line.

| Folder | Content |
|---|---|
| `raw/imaginem_longitudinal/` | ImaginEM (IDIBAPS): 351 baseline/follow-up pairs of 173 patients; FLAIR, T1, mask 1 = pre-existing, 2 = new lesion |
| `raw/msseg2_longitudinal/` | MSSEG-2 training set, 40 patients, new-lesion masks, plus `scanners.csv` |
| `raw/openms_longitudinal/` | Open MS longitudinal, 20 patients, change masks |
| `raw/openms_cross_sectional/` | Open MS cross-sectional, 30 patients, all lesions masked |
| `raw/isbi2015/` | ISBI 2015 training set (test only; the licence limits use to challenge entries) |
| `raw/lemon/` | LEMON healthy adults with 3D FLAIR (test only) |
| `raw/brainweb/` | BrainWeb phantoms (lesion filling test) |
| `interim/` | Caches written by `scripts/data/` (e.g. `imaginem_cache/`, `imaginem_cache_1mm/`), brain masks, filling test sets |
| `synthetic/` | Synthetic follow-ups and lesions (`scripts/synthesis/`) |
| `newlesion/` | New-lesion segmentation cases (`scripts/synthesis/make_newlesion_cases.py`) |
| `processed/` | Preprocessed Open MS cross-sectional pilot patients (`scripts/data/preprocess_openms_cross.py`) |
