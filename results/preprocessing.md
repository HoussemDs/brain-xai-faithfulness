# Preprocessing report

## Data

96 children, one T1 scan each, from the public Calgary preschool dataset (OSF fork 5kz2p). 50 male, 46 female. Age 3.84 years (SD 0.83, range 2.58 to 6.90).

![Cohort age and the median age-group split](figures/01_cohort_age_group.png)

Native scans: 512 x 512 in-plane matrix, 0.449 x 0.449 mm in-plane voxels, 0.9 mm slices. 95 scans have 210 slices and one has 186. All are in LAS orientation.

## Steps

Each scan goes through the same steps in `code/preprocess.py`.

1. **Bias correction (ANTs N4).** Removes the slow intensity gradient across the image caused by the coil.
2. **Brain extraction (antspynet).** A deep-learning model estimates the probability that each voxel is brain. Voxels with probability below 0.5 are set to zero.
3. **Affine registration to brain-stripped MNI152 (1 mm).** The template goes through the same brain extraction, so brain is matched to brain. Affine registration aligns a preschool brain to a standard adult template.
4. **Crop or pad to 160 x 192 x 160.** This is the input size the pretrained SFCN expects. Voxels below 0.1% of the maximum (interpolation residue) are set to zero.
5. **Normalization.** Each volume is divided by the mean of its non-zero voxels, so the typical brain intensity is 1.

The output is a float32 array per scan. The frozen SFCN then produces one feature vector of 64 x 5 x 6 x 5 = 9600 values per scan.

![Native and preprocessed scans](figures/02_raw_vs_preprocessed.png)

The left column shows the native T1 at the axial mid-slice. The right column shows the same scan after steps 1 to 5.

## Quality checks

- All 96 volumes were inspected in axial and mid-sagittal views. Some show ringing or motion artifacts (for example PS14_007, PS14_050, PS14_059 and PS14_078) and were kept.
- The non-zero voxel fraction is 0.40 to 0.42 for every volume, and Dice overlap with the template mask is at least 0.947 (`results/registration_qc.csv`).
- The age and sex in `data/manifest.csv` match the spreadsheet for all 96 scans.

![Mask fraction and intensity](figures/03_mask_and_intensity.png)

## Cohort-level checks

![Group-average brain](figures/06_group_average_brain.png)

The mean of all 96 preprocessed volumes in MNI space. The ventricles, corpus callosum, brainstem and cerebellum are visible, so registration is consistent across the cohort. Some softness is expected from an affine fit.

![Brain-voxel intensity distribution](figures/07_tissue_intensity_hist.png)

Intensity distribution of brain voxels, averaged over the cohort. This is an intensity distribution, not a volumetric segmentation.

## Feature vectors

![Feature vectors](figures/04_features.png)

Feature values from the frozen SFCN for all 96 scans, and the vector norm per scan.

## Regenerating the figures

`python code/make_prep_figures.py <preproc dir> <features dir>` reads `data/manifest.csv`, the raw scans in `full_ds/scans/` and the preprocessed volumes, and writes PNGs to `results/figures/`. The QC contact sheet (`05`) is drawn by `python code/make_fig_qc_sheet.py <preproc dir> <png>`.
