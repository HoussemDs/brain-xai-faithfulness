# Explanation checks for a pediatric SFCN: results

A public-data follow-up to Das, Duarte, Lebel and Bento (2024), *Deep learning for detecting
prenatal alcohol exposure in pediatric brain MRI* (Front. Comput. Neurosci. 18:1434421,
doi:10.3389/fncom.2024.1434421). Preregistered protocol: [OSF (jycnr)](https://osf.io/jycnr) and
[prenatal_xai_plan.md](../docs/prenatal_xai_plan.md) (post-run changes are listed in its section 9).

All results below are computed from the full cohort of 96 children. The full attribution volumes were not
saved; the statistics and tables here come from the committed `results/` artifacts. All attribution maps and
scores are computed on scans the classifier head was trained on.

## Headline

On a frozen pretrained SFCN with an age-group proxy head, the nine explanation methods disagree
sharply. Under zero fill, occlusion-based M9 has the lowest deletion AUC and early-block Grad-CAM (M2)
the highest; rankings change with the fill, so no method is claimed most faithful. Four of nine methods pass
the randomized-weight sanity check and five fail it in the first random draw, **Integrated Gradients (M4)** clearly (r = 0.92).
Methods agree only weakly with each other (mean pairwise Spearman 0.31). Region test: three regions pass both nulls under mean fill, with small effects that do not carry over to zero fill.

The value of this study is the **method verdict**, not the classifier's accuracy. It says nothing
about alcohol exposure, FASD, or the original paper's clinical regions, which require the private
PAE data.

## 1. Question

The public Calgary preschool data contains controls only, so it cannot test alcohol exposure.
This study uses **age group** (age dichotomized at the cohort median, older vs younger) as a proxy
task on the same frozen pretrained SFCN, and asks:

1. Are the explanations faithful to the model?
2. Do explanation methods agree with each other?
3. Do claims about named regions survive a corrected test?

Age is the signal the frozen brain-age SFCN actually encodes; sex was considered first and set aside
after an early screen (plan decision D11). On the final volumes sex is decoded weakly above chance
(cross-validated accuracy 0.61, permutation p = 0.04; `code/sex_decoding.py`), below age group. This **extends** the explainability step Das et al. (2024)
flagged as preliminary (a single Grad-CAM, one region tested). It does not re-examine their work.

## 2. Data and model

- **Cohort.** 96 children, one T1 scan each, public Calgary Preschool controls (OSF fork `5kz2p`,
  CC-BY 4.0). One scan per child avoids child-level leakage from repeat visits.
- **Proxy.** Age split at the cohort median (3.64 y): 48 older (label 1), 48 younger (label 0).

| Characteristic | Value |
|---|---|
| N children | 96 |
| Age, years, mean (SD) | 3.84 (0.83) |
| Age, years, range | 2.58 to 6.90 |
| Male, n (%) | 50 (52.1) |
| Female, n (%) | 46 (47.9) |

- **Preprocessing.** ANTs N4 bias correction, antspynet brain extraction, affine registration to
  1 mm MNI152 (brain-stripped template), cropped to 160 x 192 x 160, the space the SFCN was pretrained in. All 96
  were inspected in axial and mid-sagittal views; some show ringing or motion artifacts and were kept. Deviations
  from the paper (extractor, MNI vs pediatric atlas) are stated in plan decisions D3/D4.
- **Model.** Original SFCN (Peng et al. 2021), frozen six-block feature extractor. A 512-unit
  age-group head (2-logit softmax) replaces the paper's alcohol-exposure head (D12).

### The nine explanation methods

| ID | Method | ID | Method |
|---|---|---|---|
| M1 | Grad-CAM, final block (paper's method) | M6 | VarGrad |
| M2 | Grad-CAM, earlier block | M7 | LRP (EpsilonPlusFlat) |
| M3 | Saliency | M8 | Guided Backprop (negative control) |
| M4 | Integrated Gradients (32 steps) | M9 | Box occlusion on the 5x6x5 grid (inspired by ReX) |
| M5 | SmoothGrad (20 samples) | | |

## 3. Proxy classifier (sanity check, not a result)

The head only needs to learn the proxy well enough that explanations are meaningful; its accuracy is
not a scientific claim.

- Cross-validated accuracy **0.659 ± 0.092** over 50 fits (10 x 5-fold stratified CV, grouped by
  child), sensitivity 0.641, specificity 0.678.
- Linear probe on the frozen features: accuracy **0.707**, permutation p = **0.001** (1,000 perms).

The proxy is decodable above chance but modestly so: enough to attribute, not a strong model.

## 4. Faithfulness (deletion / insertion AUC)

Deletion AUC: lower is better. Insertion AUC: higher is better. 95% bootstrap CIs are resampled by child.
Zero fill:

| Method | Deletion AUC | 95% CI | Insertion AUC | 95% CI |
|---|---|---|---|---|
| M9 box occlusion | **0.239** | [0.198, 0.283] | 0.702 | [0.657, 0.747] |
| M4 Integrated Gradients | 0.535 | [0.487, 0.583] | 0.523 | [0.478, 0.566] |
| M6 VarGrad | 0.549 | [0.514, 0.584] | 0.452 | [0.401, 0.503] |
| M5 SmoothGrad | 0.555 | [0.524, 0.585] | 0.475 | [0.426, 0.523] |
| M3 Saliency | 0.576 | [0.539, 0.615] | 0.482 | [0.402, 0.560] |
| M1 Grad-CAM (final) | 0.617 | [0.551, 0.683] | 0.325 | [0.298, 0.354] |
| M7 LRP | 0.620 | [0.579, 0.660] | 0.468 | [0.430, 0.507] |
| M8 Guided Backprop | 0.625 | [0.563, 0.687] | 0.541 | [0.472, 0.610] |
| M2 Grad-CAM (early) | **0.871** | [0.844, 0.896] | 0.482 | [0.471, 0.493] |
| *Random order (baseline)* | 0.624 | [0.560, 0.686] | 0.500 | [0.405, 0.586] |

- **M9 has the lowest deletion AUC under zero fill only.** This advantage is partly by construction, because it
  scores boxes by how much removing them changes the prediction, which is what deletion measures.
- Paired insertion difference, M9 minus Guided Backprop: +0.161, 95% CI [0.058, 0.264], p = 0.002.
- Grad-CAM (M1, M2) uses a ReLU in this run.

![Faithfulness: deletion and insertion AUC](figures/08_faithfulness.png)

Per-scan spread:

![Deletion AUC of every scan](figures/16_per_scan.png)

### Three-fill check (added after the first run)

Under mean-intensity fill, insertion AUC is about 0.50 for every method and so is uninformative; deletion is lowest
for M1 and M5 (0.562). Under blur fill Guided Backprop leads (deletion 0.630, insertion 0.917). Rankings depend on
the fill. Full table with CIs: `results/faithfulness_ci_by_fill.csv`.

## 5. Randomized-weight sanity check

Spearman correlation between each method's map on the trained model and on a randomly reinitialized
model. Low correlation means the map depends on the learned weights (good); high correlation means it
is driven by the input and would look the same for an untrained network.

| Method | Spearman (trained vs random) | Verdict |
|---|---|---|
| M1 Grad-CAM (final) | -0.125 | PASS |
| M9 box occlusion | -0.095 | PASS |
| M3 Saliency | 0.233 | PASS |
| M6 VarGrad | 0.261 | PASS |
| M5 SmoothGrad | 0.301 | FAIL (marginal) |
| M8 Guided Backprop | 0.322 | FAIL (marginal) |
| M2 Grad-CAM (early) | -0.367 | FAIL |
| M7 LRP | 0.388 | FAIL |
| **M4 Integrated Gradients** | **0.925** | **FAIL (input-driven)** |

A method passes if |r| < 0.3 (a threshold fixed in the analysis code, not a registered one). M2 has a score for only 47 of 96 children (blank maps for
the rest). The check is a single random draw with complete randomization. The cascading variant of Adebayo et al.
(2018) was not run.

Post-hoc (`code/posthoc_checks.py`): with random weights drawn on a CPU instead of the GPU (same seed), M2 gives r = 0.04 on only 18 scans, which would pass, so its verdict is not stable. M2 one block deeper (conv_3): deletion 0.738 / 0.707 / 0.869 and insertion 0.576 / 0.500 / 0.534 (zero / mean / blur), sanity r = -0.08 on 48 scans. The head classifies all 96 of its training scans correctly. Every scan's mean fill is 1.0, which the model reads as the younger class, so mean-fill insertion is uninformative. Per-child 95% intervals for the four candidate regions are in `region_candidate_ci.csv`; all exclude zero. M2's blank maps follow the age group: in a post-hoc recomputation of 31 scans, the map was empty for all 20 younger children and none of the 11 older ones (`gradcam_empty_maps.csv`).

Post-hoc, five random draws (48 scans; `code/kaggle_sanity_seeds.py`, `sanity_seeds_per_scan.csv`):

| Method | Draw 1 | Draw 2 | Draw 3 | Draw 4 | Draw 5 | Passes |
|---|---|---|---|---|---|---|
| M1 Grad-CAM (final) | -0.119 | 0.020 | -0.310 | -0.032 | 0.274 | 4/5 |
| M2 Grad-CAM (early) | -0.372 | 0.036 | 0.121 | 0.073 | -0.516 | 3/5 |
| M3 Saliency | 0.232 | 0.192 | 0.232 | 0.293 | 0.234 | 5/5 |
| M5 SmoothGrad | 0.299 | 0.172 | 0.129 | 0.184 | 0.143 | 5/5 |
| M6 VarGrad | 0.260 | 0.143 | 0.106 | 0.157 | 0.117 | 5/5 |
| M7 LRP | 0.386 | 0.358 | 0.359 | 0.353 | 0.313 | 0/5 |
| M8 Guided Backprop | 0.320 | 0.313 | 0.345 | 0.362 | 0.346 | 0/5 |

![Randomized-weight sanity check](figures/09_sanity.png)

## 6. Resolution

Fraction of total attribution falling in the top 5% of voxels, and blob count. Blob count is the number
of 6-connected components among voxels at or above the map's 95th percentile of absolute attribution.
It measures fragmentation, not blob size.

- Final-block Grad-CAM (M1) gives about 3.5 blobs, M9 about 3.2 and early-block Grad-CAM (M2) about 3.8.
- SmoothGrad gives about 21,000 and Integrated Gradients about 36,000 (voxel-resolution, fragmented).

![Resolution: top-5% mass and blob count](figures/12_resolution.png)

## 7. Agreement between methods

Mean pairwise region-level Spearman correlation over the 36 method pairs is **0.31**, which is weak.
The gradient family (M3/M5/M6) agrees internally (r up to 0.99). The two Grad-CAMs are anti-correlated
(M1 vs M2 r = -0.72). M9 is most correlated with M4 (0.58) and M1 (0.56) and anti-correlated with M2 (-0.69).

![Cross-method agreement](figures/11_agreement.png)

## 8. Region test

For each of 48 Harvard-Oxford cortical regions, the region is blanked and the drop in predicted-class probability is
compared with a null of same-size masks, with every observed and null value averaged over all 96 scans. BH-FDR q = 0.05
is pooled over all 96 region-by-fill tests. The primary fill is mean intensity; zero fill is a check. The registered
null uses 200 random voxel sets inside the cortical atlas; the sensitivity null (added after the first run) uses 500
contiguous translated regions. Sampling for a region stops once it can no longer pass the correction.

| Fill | Region (passes both nulls) | Effect | q, registered null | q, sensitivity null |
|---|---|---|---|---|
| mean | Precentral Gyrus | 0.094 | 0.009 | 0.048 |
| mean | Superior Parietal Lobule | 0.033 | 0.009 | 0.048 |
| mean | Middle Frontal Gyrus | 0.029 | 0.009 | 0.048 |
| zero | Subcallosal Cortex | 0.240 | 0.009 | 0.048 |

Under the registered null 31 regions pass with mean fill and 36 with zero fill, but 24 of the 31 change the
probability by less than 0.01: scattered voxels barely move the output, so this null is easy to pass. The three
mean-fill regions that also pass the contiguous null are candidates only. Their effects are small, their q-values sit
just under 0.05, and none of the three passes under zero fill. No claim is made about anatomy in preschool children.
Method-to-masking correlations (zero fill) reach at most 0.33 (final-block Grad-CAM, p = 0.02, not significant after
correction over nine methods).

![Region masking under both nulls](figures/10_region_nulls.png)

![Masking effects on the brain](figures/17_region_brain.png)

## 9. Layer probes (H5)

Registered comparison, raw activations, 10x repeated 5-fold child-grouped CV: the third block (`conv_2`, registered
as "block 2"; the code numbers blocks from zero) gives accuracy **0.697** (AUC 0.761) and block 6 gives **0.687**
(AUC 0.745). Depth does not help here. No inferential test was run on the gap.

Exploratory depth profile of all six blocks (features pooled to the 5x6x5 grid;
`results/layer_probe_metrics.csv`):

| Block | Accuracy | AUC [95% CI over children] | Age Spearman |
|---|---|---|---|
| 1 (conv_0) | 0.452 | 0.492 [0.286, 0.506] | 0.19 |
| 2 (conv_1) | 0.595 | 0.641 [0.566, 0.783] | 0.47 |
| 3 (conv_2) | 0.532 | 0.576 [0.468, 0.695] | 0.42 |
| 4 (conv_3) | 0.595 | 0.650 [0.590, 0.796] | 0.52 |
| 5 (conv_4) | 0.726 | 0.797 [0.716, 0.887] | 0.57 |
| 6 (conv_5) | 0.690 | 0.745 [0.646, 0.843] | 0.24 |

Block 6 minus block 3 in AUC: +0.170 [0.051, 0.285]; minus block 2: +0.072 [-0.039, 0.177]. This pooled-feature
analysis differs from the registered raw-activation comparison and does not change its verdict.

![Layer probes](figures/14_layer_probes.png)

## 10. Qualitative example

One representative scan (CL_DEV_023) across all nine methods. **Early-block Grad-CAM (M2) is empty for this scan after its ReLU.**

![Attribution maps across methods, one scan](figures/15_methods_example.png)

## 11. Pre-specified hypotheses

| # | Hypothesis | Verdict |
|---|---|---|
| H1 | Grad-CAM coarser than IG/SmoothGrad | Supported on blob count (M1 about 3.5, M2 about 3.8, SmoothGrad about 21,000, IG about 36,000), not on top-5% mass. |
| H2 | Large regions survive correction more than small named structures (pons, CC) | Not tested as registered: pons and CC are not in the cortical atlas. |
| H3 | IG & SmoothGrad correlate more with each other than with Grad-CAM | Supported descriptively. IG-SmoothGrad r = 0.85, IG-M1 r = 0.13, SmoothGrad-M1 r = -0.02. No formal dependent-correlation test run. |
| H4 | At least one method differs trained vs randomized (sanity) | Supported. Most methods differ; M4 Integrated Gradients is the clear exception (r = 0.92). |
| H5 | block6 probe > block2 probe | Not supported. Raw activations, repeated CV: third block 0.697, block 6 0.687. See section 9. |
| H6 | Age-group accuracy beats chance (child-level label-permutation) | Supported. Probe accuracy 0.707, permutation p = 0.001 (1,000 perms). |

Registered hypotheses (OSF jycnr) are H1-H6 above. Not registered, reported as exploratory deviations
(plan section 9): the null-model revision and its effect on region survival (elaborates H2); the
random-order baseline; the method-to-masking correlation analysis; the Ridge regression on continuous age (R2 = -0.32);
fine-tuning the SFCN (pre-specified out of scope, not run).

## 12. The six open questions about the original analysis

From plan section 2, each marked against what this public-data study can show:

1. **The 5x6x5 explanation grid is coarser than the named structures.** *Confirmed.* Grad-CAM maps
   resolve to a handful of blobs on the 5x6x5 grid (section 6), coarser than regions such as the corpus
   callosum or pons.
2. **Only one named region was tested, and not significantly.** *Extended.* All 48 cortical regions were tested (section 8); no anatomical claim is firm.
3. **Possible site / recruitment confound.** *Not testable.* PAE scans are not public.
4. **Possible age confound.** *Not addressed here.* Age is the proxy target in this study, so it cannot be a
   confound of it.
5. **Possible child-level leakage from repeated scans.** *Addressed by design.* This study uses one scan
   per child and child-grouped CV. The public T1 sheet lists 279 scans for these 96 children (repeat visits),
   which is why the analysis is at the child level (README, plan section 3).
6. **The sample (279 controls) does not match the labelled public data.** *Explained.* The labelled public
   release has 279 T1 scans from 96 unique children (plan section 3).

## 13. Limitations and scope

- n = 96; a single proxy task; one cortical atlas; no PAE data.
- The region results depend heavily on the null: the registered random-voxel null is easy to pass, and the contiguous
  null was added after the first run.
- The random-order baseline is a random voxel ordering, which is a weaker null than a sparsity-matched
  random map.
- Method-to-masking correlations use the same 48 regions and inherit their spatial autocorrelation.
- The sample was fixed by data availability, with no a priori power calculation; small effects may be missed.
- All maps and scores are computed on training scans, so method rankings could differ on unseen scans.
- The sanity verdicts for M1, M2 and M5 depend on the random draw; M4 and M9 were checked with one draw.
- An adult atlas is applied to preschool brains after affine registration only, so region names are approximate.
- **This validates an explanation protocol on an age-group proxy in public controls.** It says nothing
  about alcohol exposure, FASD, or the paper's clinical regions. The deliverable is the method verdict:
  report faithfulness under more than one fill, treat Integrated Gradients with caution on this model, and
  never report a single method's regions without a corrected test.

## 14. Next steps

Cross-fitted attribution (each scan explained by a head trained without that child) and random-weight
draws for M4 and M9. Optional fine-tuning (H7). PAE-data access via collaboration would be required to extend any of this to
the clinical question. A larger region null (N_NULL = 1,000) would need split Kaggle runs, because one
kernel is capped at 12 hours.
