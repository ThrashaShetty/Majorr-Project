# Results: multi-dataset study, uncertainty, refinement and dashboard (2026-12-25)

> **Status.** Everything in this file is **exploratory** and was produced after the confirmatory
> analyses were frozen (spleen v3: `results/v3/REPORT.md`; external CT: `results/external_ts/`).
> It does not change any confirmatory result. Interactive view: `frontend/results.html`.

## 1. What was run

| Run | Script | Output folder |
|---|---|---|
| v3 uncertainty and simulated clicks (spleen, 33 patients, 156 slices) | `experiments/exploratory/v3_uncertainty_and_clicks.py` (GPU copy) | `results/exploratory/20261225T071358Z_v3_unc_clicks/` |
| Dashboard end-to-end check with real SAM | `experiments/exploratory/dashboard_e2e_check.py` | `results/exploratory/20261225T071730Z_dashboard_e2e/` |
| All 4 methods + uncertainty + clicks on 5 datasets | `evaluate_methods.py` (uses `evaluate_organ.py`, `evaluate_skin.py`) | `results/exploratory/methods_<dataset>_<stamp>/` |

Common protocol: SAM ViT-B (`sam_vit_b_01ec64.pth`), seed 42, every 5th axial slice, HU window −200…300,
512×512, slices with ≥ 50 foreground pixels, case-level 80/20 split (`split_cases`), support box from the
most similar other-patient slice (64×64 thumbnail cosine). Skin: PH2 (Kaggle copy, 384×384), each image is
a query once and the support is the most similar other image. Statistics: per-patient (or per-image) mean
Dice; paired Wilcoxon signed-rank vs Baseline, Holm-corrected over three comparisons; Spearman ρ for
uncertainty. Every run reproduced the earlier Baseline Dice exactly (0 mismatches, 0 failures).

Datasets: MSD Task09 Spleen, Task03 Liver (label ≥ 1), Task07 Pancreas (label ≥ 1), Task06 Lung (tumour), PH2.
The multi-dataset spleen run uses the earlier 8-patient exploratory test split; the confirmatory spleen
result is the 33-patient v3 study.

## 2. Comparison of the four methods (Objectives 7 and 8)

Mean Dice (↓ significantly worse than Baseline, ↑ significantly better, = not significant; Holm, α = 0.05):

| Dataset | Modality | n | Baseline | Enhanced v2 | A5 | Single-mask |
|---|---|---|---|---|---|---|
| Skin lesions | Dermoscopy (RGB) | 200 images | 0.829 | 0.762 ↓ | 0.828 = | 0.711 ↓ |
| Liver | CT | 26 patients | 0.646 | 0.477 ↓ | 0.646 = | 0.376 ↓ |
| Spleen | CT | 8 patients | 0.419 | 0.332 = | 0.463 = | 0.307 = |
| Pancreas | CT | 56 patients | 0.298 | 0.188 ↓ | 0.292 = | 0.170 ↓ |
| Lung tumour | CT | 13 patients | 0.011 | 0.042 ↑ | 0.013 = | 0.070 ↑ |

| Dataset | Enhanced v2 − Baseline (Holm p) | A5 − Baseline (Holm p) | Single − Baseline (Holm p) | A5 kept Baseline box |
|---|---|---|---|---|
| Skin lesions | -0.067 (1.0e-06) | -0.001 (0.593) | -0.119 (5.3e-12) | 98% |
| Liver | -0.169 (8.9e-08) | -0.000 (0.496) | -0.270 (8.9e-08) | 96% |
| Spleen | -0.087 (0.250) | +0.044 (0.094) | -0.112 (0.219) | 74% |
| Pancreas | -0.110 (1.1e-06) | -0.006 (0.624) | -0.129 (1.3e-07) | 79% |
| Lung tumour | +0.031 (0.031) | +0.002 (0.125) | +0.060 (0.031) | 88% |

Precision, recall, IoU, boundary IoU and inference time per method are in each run's `summary.json`
and on the results page.

## 3. Uncertainty vs Dice (Objective 4)

**Spleen v3 (33 patients, 156 slices).** Spearman ρ with Dice; negative means higher uncertainty, worse mask.

| Score | Slice level ρ (p) | Patient level ρ (p) |
|---|---|---|
| Baseline entropy | −0.240 (0.0025) | −0.257 (0.148) |
| Baseline disagreement | −0.276 (0.0005) | −0.312 (0.078) |
| Baseline variance (K = 8) | −0.358 (4.3e-6) | −0.001 (0.997) |
| A5 entropy | −0.385 (7.1e-7) | −0.320 (0.070) |
| A5 disagreement | −0.314 (6.7e-5) | −0.211 (0.239) |
| A5 variance (K = 8) | **−0.561 (2.5e-14)** | **−0.428 (0.013)** |

**All datasets (Baseline prompt).** "Unit" is patient level for CT; skin has one image per unit.

| Dataset | Entropy ρ slice (p) | Entropy ρ unit (p) | Variance ρ slice (p) | Variance ρ unit (p) |
|---|---|---|---|---|
| Skin lesions | -0.608 (1.3e-21) | – | -0.458 (9.3e-12) | – |
| Liver | -0.419 (1.5e-30) | -0.830 (1.5e-07) | -0.353 (1.6e-21) | -0.521 (0.006) |
| Spleen | -0.083 (0.553) | +0.000 (1.000) | -0.040 (0.777) | -0.095 (0.823) |
| Pancreas | -0.017 (0.747) | +0.109 (0.423) | -0.126 (0.015) | -0.148 (0.275) |
| Lung tumour | +0.081 (0.510) | +0.079 (0.798) | +0.129 (0.294) | +0.035 (0.910) |

## 4. Interactive refinement (Objective 5)

Spleen v3, patient-mean Dice after 0–5 simulated clicks:
Baseline 0.494 → 0.733 → 0.811 → 0.847 → 0.879 → 0.889; A5 0.518 → 0.648 → 0.802 → 0.837 → 0.877 → 0.886.

All datasets (slice-level mean, so click 0 differs slightly from the per-patient Dice in §2):

| Dataset | 0 | 1 | 2 | 3 | 4 | 5 clicks |
|---|---|---|---|---|---|---|
| Skin lesions (Baseline) | 0.829 | 0.850 | 0.900 | 0.929 | 0.935 | 0.944 |
| Liver (Baseline) | 0.659 | 0.727 | 0.794 | 0.850 | 0.894 | 0.914 |
| Spleen (Baseline) | 0.356 | 0.704 | 0.783 | 0.834 | 0.878 | 0.866 |
| Pancreas (Baseline) | 0.285 | 0.415 | 0.526 | 0.620 | 0.697 | 0.754 |
| Lung tumour (Baseline) | 0.022 | 0.274 | 0.420 | 0.528 | 0.573 | 0.595 |

## 5. Dashboard check with the real model (Objectives 6 and 9)

`dashboard_e2e_check.py` drove the extended API in-process with the real checkpoint on a spleen pair
(support case_008 slice 20 → query case_002 slice 80): **12 of 12 checks passed**: health; segment with each of
the 4 methods (prompts, mask, overlay and uncertainty maps decode); refine with a positive and a negative click
(Dice 0.913 → 0.963 → 0.963); reset; history (one row per call); compare; CSV, HTML and PDF export.
Evidence: `evidence.json` and images in the run folder; shown on `frontend/results.html`.

## 6. Conclusion against the consent-form objectives

| # | Objective | Result | Status |
|---|---|---|---|
| 1 | Few-shot SAM segmentation framework | Built; Baseline Dice 0.494 (spleen v3), and 0.011–0.829 across 5 datasets | Done |
| 2 | Background-focused prompting (FoB: BPPC, BCM, SPR) | Implemented as specified. Worse than Baseline on spleen v3 (−0.165, Holm 6e-4), external CT (−0.163), skin, liver and pancreas; better only on lung tumour, where all methods are near 0 | Done (negative result) |
| 3 | Adaptive prompting | Rule-based A5 equals Baseline: +0.024 (n.s.) on spleen v3, −0.002 external, no significant difference on 5 of 5 datasets | Done (no significant gain) |
| 4 | Uncertainty-aware segmentation | Scores flag unreliable masks where SAM often succeeds: liver patient-level entropy ρ −0.830, skin ρ −0.608, spleen A5 variance ρ −0.561 (slice) / −0.428 (patient). Weak on pancreas, absent on lung tumour | Done (exploratory) |
| 5 | Interactive refinement | Dice rises with clicks on every dataset: spleen v3 0.494 → 0.889 after 5 clicks; lung tumour 0.022 → 0.595 | Done (simulated user) |
| 6 | Visualization dashboard | `frontend/dashboard.html` verified with real SAM (12/12); results page `frontend/results.html` | Done |
| 7 | Evaluation with Dice, IoU, precision, recall, boundary IoU | Reported for every method and dataset | Done |
| 8 | Compare Baseline, FoB-enhanced and proposed framework | §2 and the confirmatory studies | Done |
| 9 | Experiment history and reports | SQLite history, compare, CSV/HTML/PDF export; verified with real SAM | Done |
| 10 | Cross-domain generalization | Cross-institution CT (MSD → TotalSegmentator, 74 patients) replicates the findings; the method comparison also holds across 4 CT targets and dermoscopy. No MRI (CHAOS not run) | Partial (no cross-modality MRI) |

**Summary paragraph (for the report and slides).** We built a few-shot SAM segmentation framework with
background-aware prompting (BPPC, BCM, SPR), a rule-based adaptive variant (A5), uncertainty maps, click
refinement and a dashboard, and evaluated them under one fixed protocol. The background-aware prompts did not
improve on plain box prompting: on the held-out spleen study Dice fell from 0.494 to 0.329, the drop replicated
on an external CT cohort (0.452 → 0.289), and it held on liver, pancreas and skin lesions. Adaptive selection
(A5) recovered Baseline performance but gave no significant gain. As the consent form states, improvements are
reported only where the evaluation supports them, so the contribution is a controlled, reproducible negative
result for background prompting, together with two features that did help. Uncertainty scores track
segmentation error (strongly on liver and skin, moderately on spleen), and a few corrective clicks raise Dice
substantially on every dataset (spleen 0.494 → 0.889 in five clicks). The main limit is the prompt source:
boxes borrowed from other patients work for large, consistently placed targets and fail for small, variable
ones such as lung tumours (Baseline 0.011, while the ground-truth box gives 0.734 in the earlier exploratory GT-box run).
