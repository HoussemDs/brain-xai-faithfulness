# Preregistered plan: explanation checks for a pediatric SFCN

OSF Preregistration: [jycnr](https://osf.io/jycnr)

Commit this file before the first attribution run. Changes after that go in the decision log (section 8).

## 1. Question

The public Calgary preschool data has controls only, so it cannot test alcohol exposure. This study uses age group (age dichotomized at the cohort median, older vs younger) as a proxy task on the same frozen pretrained SFCN. Age is chosen because the frozen SFCN is a brain-age model, so age is the signal its features actually encode; a sex proxy was considered first (see decision D11). The questions are:

1. Are the explanations faithful to the model?
2. Do explanation methods agree with each other?
3. Do claims about named regions survive a corrected test?

Out of scope: alcohol exposure, FASD, reproducing the paper's accuracy, and fine-tuning (H7, later).

## 2. Source paper

Das, Duarte, Lebel and Bento (2024), doi:10.3389/fncom.2024.1434421. Checked against the PDF:

- Frozen pretrained SFCN, six convolutional blocks, new head.
- 279 public controls and 122 PAE scans (PAE not public). 5-fold CV, 80/10/10 per fold. The paper does not say whether splits were grouped by child.
- Explanations: Grad-CAM only, described as preliminary.
- One test on explanations: white matter volume, t = -0.73, p = 0.47. No test for the other named regions (corpus callosum, cerebellum, pons).
- Voxel size 0.9 mm isotropic.

This study examines six open questions about the original analysis. Each will be marked confirmed, refuted, or not testable:

1. The 5 x 6 x 5 explanation grid is coarser than the named structures.
2. Only one named region was tested, and not significantly.
3. Possible site or recruitment confound (PAE and control scans came from different studies).
4. Possible age confound.
5. Possible child-level leakage from repeated scans.
6. The sample (279 controls) does not match the labelled public data (section 3).

## 3. Data and cohort

- Source: OSF fork `5kz2p` (CC-BY 4.0), labels from the spreadsheet `All_Datasets` sheet.
- 126 children have sex labels. The T1 sheet lists 279 scans, but these belong to only 96 unique children (repeat visits); those 96 are exactly the labelled children who have any T1 scan. The manifest has all 96, one scan per child.
- The cohort is loaded in two passes because the spreadsheets hyphenate some IDs differently: the labels sheet writes `PS1064-1`, the T1 sheet writes `PS1064-10-1`, and the file is `PS1064101.nii.gz`. The first pass matches the IDs that line up directly; the second pass (`code/fetch_extra_scans.py`) joins on the T1-sheet ID with hyphens removed and recovers the remaining 11 children (decision D1).
- Analysis cohort: one labelled scan per child, the 96 in the manifest (decision D1).
- Ages and sex, current manifest (n = 96): age 3.84 years (SD 0.83, range 2.58 to 6.90); 50 male, 46 female. Proxy task is age dichotomized at the cohort median (3.64 years): 48 older, 48 younger.

## 4. Model and preprocessing

**Model.** Pretrained SFCN (Peng et al. 2021 architecture), six convolutional blocks frozen, output feature map 64 x 5 x 6 x 5 (9600 values).

**Head.** An age-group classifier on the frozen features (older vs younger, age split at the cohort median): flatten, 512-unit dense, ReLU, dropout 0.5, linear layer with 2 outputs, Adam, learning rate 1e-3, 100 epochs. The paper's head was trained on alcohol-exposure labels, which are not public, so it cannot be reproduced; this head replaces it (decision D12).

**Preprocessing (complete).** ANTs N4 bias correction, antspynet brain extraction, affine registration to MNI152 (1 mm), center crop to 160 x 192 x 160, normalization by the mean of positive voxels. The paper used FSL-BET + SynthStrip for stripping (D3) and registered to a pediatric atlas; this study registers to MNI152 to match the frozen SFCN's pretraining space (D4). N4 bias correction is used in both.

Status: complete for all 96 children. Preprocessing ran on Kaggle in two batches, matching the two loader passes (section 3). All 96 volumes are finite and 160 x 192 x 160, all 96 feature vectors are 9600 values and finite, and labels match the spreadsheet. Three scans needed a second preprocessing pass and now pass visual QC: PS14_086 (first output was noise, now replaced), PS0536101 (raw file truncated, re-downloaded from OSF) and PS1432101 (first output streaked). Visual QC of all 96 mid-slices was completed, so all 96 scans are in the analysis.

## 5. Hypotheses

Write down before running. Mark each supported, refuted, or inconclusive.

**H1 (resolution).** Grad-CAM (M1) is smoother and coarser than Integrated Gradients (M4) and SmoothGrad (M5).
Measure: fraction of attribution in the top 5% of voxels; blob count.

**H2 (region effects).** Only large regions survive masking and correction. Small named structures (pons, corpus callosum) do not.
Measure: corrected p-values from the region masking test.

**H3 (method agreement).** M4 and M5 agree with each other more than either agrees with M1.
Measure: pairwise Spearman correlation of region-level scores.

**H4 (sanity).** For at least one method, randomized-weight maps differ from trained-weight maps. The test decides which methods pass.
Measure: Spearman correlation, trained vs randomized.

**H5 (layers).** A linear probe on block 6 predicts age group better than a probe on block 2.
Measure: cross-validated probe accuracy per block.

**H6 (signal gate).** Age-group accuracy beats chance under a child-level label-permutation test; near chance means the explanations are not interpretable.
Measure: cross-validated probe accuracy and its permutation p-value (older-vs-younger, median split).

**H7 (future).** Fine-tuning the last block changes deeper layers more than early ones. Measure: linear CKA per block. Not in this analysis.

## 6. Methods

Same test scans and trained SFCN for all. The registered text names `code/run_all_methods.py` and `code/rex_3d.py`; neither is in this repository. The reported results come from `code/kaggle_features.py`, `code/kaggle_attributions.py` and `code/kaggle_region_test.py`.

| ID | Method | Implementation |
|---|---|---|
| M1 | Grad-CAM, final conv block (paper's method) | captum `LayerGradCam` |
| M2 | Grad-CAM, earlier block | captum `LayerGradCam` |
| M3 | Saliency | captum `Saliency` |
| M4 | Integrated Gradients, 32 steps | captum `IntegratedGradients` |
| M5 | SmoothGrad, 20 samples, sigma 0.1 | captum `NoiseTunnel` (smoothgrad) |
| M6 | VarGrad | captum `NoiseTunnel` (vargrad) |
| M7 | LRP, EpsilonPlusFlat rule | zennit |
| M8 | Guided Backprop (negative control) | captum |
| M9 | ReX, 3D occlusion responsibility on the 5 x 6 x 5 grid | `code/rex_3d.py` |


## 7. Metrics and statistics

- **Faithfulness:** deletion and insertion AUC (top 5, 10, 20, 30% of voxels).
- **Sanity:** Spearman correlation, trained vs randomized weights, per method and scan.
- **Resolution:** fraction of attribution in the top 5%; blob count.
- **Agreement:** pairwise Spearman correlation of region scores.
- **Region test:** Harvard-Oxford regions (decision D5); mean-intensity masking with zero as a check; 200 random same-size regions as the null.
- **Uncertainty:** 95% bootstrap CIs (10,000 resamples), resampled by child.
- **P-values:** permutation tests, 10,000 permutations.
- **Multiple comparisons:** Benjamini-Hochberg, q = 0.05, across all method-by-region tests. Report raw and corrected p-values, including non-significant ones.
- **Classifier:** 5-fold stratified, grouped by child, repeated 10 times. Permutation test (1,000) against chance.
- **Power:** all 96 scans are used. The sample is fixed by data availability, with no a priori power calculation, so only large region effects are likely to be detectable. H3 and H4 do not depend on effect size.
- Log every test (method, region, raw p, corrected p, n). Tests run after seeing data are exploratory.

## 8. Stop rules and decisions

**Stop and report if:**
- The classifier is at chance after the preprocessing is checked.
- The randomized-weight check fails for every method. This suggests a bug, not a finding.

**Decision log**

| ID | Decision | Status |
|---|---|---|
| D1 | Cohort: all 96 children on the fork with a demographic label (age, sex) and a usable T1, one scan each. Loaded in two passes (section 3); the second pass (`code/fetch_extra_scans.py`) recovers the 11 children whose T1-sheet IDs use different hyphenation. Cohort finalized at 96 after data QC and before any attribution or classifier run | Decided: 96 |
| D2 | Data source: OSF fork `5kz2p` (`axz5r` is empty) | Done |
| D3 | Skull stripping: antspynet brain extraction instead of the paper's FSL-BET + SynthStrip. antspynet is a modern deep-learning extractor of comparable robustness, kept in one Python toolchain (BET alone was a concern on pediatric heads). Bias correction is N4 in both (paper: N4 via SimpleITK; here: N4 via ANTs), so N4 is not a deviation. QC'd on all 96 scans; deviation stated in the write-up | Done |
| D4 | Registration: affine (linear, FLIRT-equivalent) to 1 mm MNI152, crop to central 160 x 192 x 160. The paper registered to a pediatric atlas; MNI152 is chosen instead because the frozen SFCN was pretrained on UK Biobank T1 linearly registered to 1 mm MNI152 and cropped to 160 x 192 x 160 (Peng/Gong et al. 2021), so inputs stay in the model's native space and the frozen features remain valid. Trade-off: affine of preschool brains to an adult template adds some warping | Done |
| D5 | Region atlas: Harvard-Oxford cortical (MNI152 1 mm, already in prep_output/nilearn_data), cropped to 160 x 192 x 160 to match the volumes. Subcortical and cerebellar Harvard-Oxford atlases are added at the region test for pons/brainstem and cerebellum | Decided |
| D6 | Masking: mean intensity, zero as a check | Done |
| D7 | LRP rule: EpsilonPlusFlat | Done |
| D8 | Split unit: child, repeated grouped 5-fold | Done |
| D9 | Attribution caps: IG 32 steps, SmoothGrad 20 samples | Done |
| D10 | ReX is method M9 | Decided |
| D11 | Proxy task: age group (age dichotomized at the cohort median, older=1). Sex was the original proxy, but an early screen placed sex decoding near chance. On the final volumes the frozen features decode sex weakly above chance (cross-validated acc 0.61, permutation p 0.04; code/sex_decoding.py), still below age group. Age is the signal the brain-age model encodes and is used instead. PAE excluded | Changed |
| D12 | Head: age-group classifier (2 outputs), replacing the paper's alcohol-exposure head, which cannot be reproduced without the labels | Decided |

Open items before the first attribution run: none for the data.
## 9. Amendments after the first run (exploratory)

The sections above follow the registered protocol, with later status notes added (for example in sections 3, 4, 6 and 8); the frozen version is the OSF registration. The changes below were made
after the first full run and are reported as exploratory deviations in the paper (Section "Deviations
and exploratory analyses").

| ID | Registered | Changed to | Why |
|---|---|---|---|
| A1 | Not registered as a change. The registered null (200 random same-size regions, section 7) stays the primary test. | Added a sensitivity null: 500 random regions drawn as contiguous translations of the real mask inside gray matter | Added after the first run, because every mean-fill p-value under the registered null sat near 1 and the scattered null is poorly matched to region shape |
| A2 | BH across all method-by-region tests (section 7) | BH pooled over all 96 region-by-fill tests (the masking test has no method dimension), after merging the mean-fill and zero-fill runs | Per-fill (48-region) correction is reported alongside in the paper |
| A3 | Not registered | Random-order baseline for deletion/insertion AUC | The 0.5 chance value assumed in the first draft was not measured |
| A4 | Not registered | Method-to-masking Spearman (48 regions), permutation p | Tests whether any method's regions track the model's masking dependence |
| A5 | Insertion CI and paired test not registered | Insertion bootstrap CI by child; paired ReX minus Guided Backprop bootstrap | Insertion was reported as a mean only; the claim needed a test |
| A6 | Classifier permutation test (1,000) run in every run | Skipped in the masking runs (N_PERM_ACC = 0) | Compute budget; the permutation result is taken from the original run |
| A7 | H5 compares block 6 with block 2 | Block 2 was implemented as `feature_extractor.conv_2`, which is the third block (the code numbers blocks from zero). The same layer is the early Grad-CAM layer of M2 | Naming slip found after the first run; reported openly in the paper |
| A8 | Probe comparison under the same repeated-CV framework as the classifier | First run used one CV split. Repeated 10x5-fold child-grouped CV, ROC AUC and ridge age regression added for all six blocks, run on Kaggle CPU (`code/layer_probe_metrics.py`) | Single-split accuracy is too coarse at n = 96 (one child is 0.0104) |
| A9 | Not registered | Mutual-information agreement check, and outside-brain attribution share per method | Spearman may miss non-monotonic agreement; Grad-CAM maps looked border-heavy |
| A12 | 200 random same-size regions; number of scans per null value not specified | Every observed and null value is the mean over all 96 scans; random voxel sets are drawn inside the cortical atlas; null sampling for a region stops once its final p is certain to exceed 0.05 (no BH decision changes). Added 2026-12-27 | A null value must be computed on the same scans as the observed effect |
| A13 | Subcortical and cerebellar Harvard-Oxford atlases added for pons, brainstem and cerebellum (D5) | Not added; only the cortical atlas was used, so pons and corpus callosum were not tested | Not run |
| A14 | M9 is 3D ReX (section 6, D10) | Single-pass box occlusion on the 5x6x5 grid; ReX's causal search is not run | Implementation is a simplification inspired by ReX |
| A15 | Not registered | Post-hoc CPU checks: training-scan accuracy, mean-fill behaviour, per-child intervals for four regions, Grad-CAM at other blocks and empty maps (`code/posthoc_checks.py`, `code/gradcam_depth.py`). Added December 2026 | To explain results seen after the main runs |
| A16 | Same test scans for all methods (section 6) | All 96 scans were explained by a head trained on all 96, so none is a held-out test scan | Noted after the runs |
| A17 | One randomized-weight draw per method | Post-hoc: five draws for M1, M2, M3, M5, M6, M7 and M8 on 48 scans (`code/kaggle_sanity_seeds.py`) | The close verdicts needed a repeat; the first-draw verdicts stay the reported ones |

Results of all of these analyses are reported in the paper.

## 10. Faithfulness under mean and blur fills (2026-11-08, exploratory, pre-run)

Recorded before the run. Motivation: zero-fill deletion and insertion can measure the model's response to
out-of-distribution blanking, not faithfulness. Two in-distribution fills are added, and zero fill is re-run in
the same code path as a reproducibility check.

| ID | Change | Definition |
|---|---|---|
| A10 | Faithfulness reported under three fills, not zero only | Zero: fill value 0 (as before). Mean: the scan's own mean intensity over brain voxels (voxels > 0). Blur: Gaussian blur of the same scan, sigma = 4 voxels (1 mm grid), `scipy.ndimage.gaussian_filter` with `mode="nearest"`. Deletion replaces the top-ranked voxels with the fill; insertion starts from the fill and restores the top-ranked voxels. |
| A11 | Model reused, not retrained from scratch | Same frozen SFCN, same cached 9600-dim features, same seeded age head (CV repeats, seed 0). The run must reproduce the proxy metrics before any faithfulness number is used. Attribution maps are recomputed (they were not saved). |

Reported per fill: deletion AUC with bootstrap-by-child CI, insertion AUC with CI, the random-order baseline per fill,
and the paired ReX minus Guided Backprop insertion difference per fill.
