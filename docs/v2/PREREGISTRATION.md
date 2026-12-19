# Phase 5 pre-registration (ReS evaluation)

Written and committed **before** `experiments/v2/phase5.py` was first run. The commit that adds this file
precedes the commit that adds `experiments/v2/results/phase5/`. Any later change to this file must be logged in
the amendment section, with its date and reason.

## 0. Honest status of this pre-registration

ReS is **not** an untouched test set. Phases 1–4 used it for every design decision: the error model (β = 0.42),
hypothesis design, the smoke runs, and the label fix (§6). So the ReS results below are **development-set
results**, even though the procedure is cross-validated. Pre-registering fixes the analysis (one primary metric,
one primary comparison, fixed arms, a fixed candidate set for model selection, fixed strata) and removes further
forks. It cannot remove the earlier ones. Confirmatory evidence needs the new dataset of §9 of the brief
(`docs/v2/DATASET_PROTOCOL.md`).

## 1. Data and protocol

* ReS: 100 pairs, 162 directed moves, annotated source masks (the deployed segmentation path, Stage D, is not
  implemented; every result is labelled "annotated masks").
* Inference inputs: one RGB photo, the source mask, and the drop point q = bottom centre of the destination's full
  extent. These are the benchmark's simulated user inputs, as in V1.
* Label: y = log(w_target / w_source). w_target is the width of the full (amodal) destination extent where
  annotated, otherwise the visible destination width. This is identical to the released `moves.csv`.
* Outer CV: 5 folds, fold = (pair index − 1) mod 5 (pair-grouped, as in V1).
* Two protocols, never mixed in one table:
  * **A, automatic:** no knowledge of the user's intent.
  * **B, foreground intent given:** the 58 moves with annotated growth > 1.1, as in the V1 foreground table. The
    arms may use the fact that the move enlarges.

## 2. Primary metric and primary comparison

* **Primary metric:** mean absolute log-scale error, mean |ŷ − y| over the 162 moves (protocol A).
* **Primary comparison:** E12 vs E2, the difference in mean |ŷ − y| with a pair-cluster bootstrap 95 % CI
  (10,000 resamples, seed 0). E12 counts as better only if the whole CI is below 0.
* **Secondary comparisons** (Holm-adjusted across these four; adjusted two-sided p from the bootstrap):
  1. E10 vs E9: adaptive vs equal-weight fusion of the same cues.
  2. E12 vs E1: vs the raw depth ratio.
  3. E12 vs E3: vs V1 depth + drag.
  4. E7 vs E1: perspective (horizon) vs raw depth.
* Everything else (metrics, strata, protocol B, risk–coverage) is descriptive.

## 3. Arms

| Arm | Definition | Source |
|---|---|---|
| E0 | s = 1 | released V1 `fixed` |
| E1 | raw metric-depth ratio | released V1 `symmetric` |
| E2 | fitted depth-only model (CV) | released V1 `depth_fit` |
| E3 | depth + drag calibration (CV) | released V1 `combined` |
| E4 | support plane: the source-plane line rule (H2, same plane), raw; H1 if absent | V2 hypotheses |
| E5 | foreground-conditioned solver: **protocol B only** | released V1 `conditioned` |
| E6 | statistical prior. A: training-fold mean of y. B: released V1 `median_growth` | V2 / released |
| E7 | perspective: horizon line rule H3 (GeoCalib), raw; H1 if absent | V2 hypotheses |
| E8 | depth-layer reprojection | **not implemented: reported as not run** |
| E9 | equal-weight mean of the available raw H1, H2 (all planes), H3, H23 | V2 hypotheses |
| E10 | adaptive fusion, fixed a-priori configuration: all cues, heteroscedastic, shrunk gain (β ~ N(1, 0.25²)), H3 gate on, prior on, z = 2, outlier = 0.1 | `translation_v2` |
| E11 | joint segmentation and translation | **not implemented (Stage D): reported as not run** |
| E12 | "complete" V2 (minus Stage D/E): configuration chosen by **nested CV** from the candidate set below | `translation_v2` |

E12 candidate set (fixed now). Inner loop: leave one training fold out over the 4 training folds; choose the
lowest mean |ŷ − y|; ties go to the earlier entry.

1. H1+H2, no gain
2. all cues, no gain
3. all cues, no gain, H3 gate
4. all cues, full inversion
5. all cues, shrunk gain 0.25, H3 gate (= E10)
6. H1, full inversion

**H3 gate** (fixed now): keep H3/H23 only if the source plane's vanishing line is within 0.2·H of the GeoCalib
horizon at the centre column, and the source plane has ≥ 6 inliers within 1.5 radii of q. The threshold 0.2 was
chosen from the label-free distribution of this feature (54 of 144 H3 moves pass). Labels were not used.

## 4. Metrics (all reported per arm)

With e = ŷ − y and APE = 100·|exp(e) − 1|:

* MAPE = mean APE; MdAPE = median APE; mean |e|.
* Hit@5/10/20 % = fraction with APE ≤ 5, 10, 20.
* Direction accuracy = fraction with sign(ŷ) = sign(y), among moves with |y| ≥ log 1.05.
* Probabilistic arms (E10, E12):
  * coverage of the central 80 % and 95 % Gaussian intervals;
  * mean Gaussian NLL;
  * risk–coverage curve with the move ordering given by the posterior sd, and its area (AURC).
* Not applicable here, so reported as N/A with the reason:
  * segmentation IoU, visible/amodal IoU and joint success (annotated masks);
  * contact error and 3D translation error (no measured ground truth);
  * occlusion P/R/F1 and PSNR/SSIM/LPIPS (rendering is not evaluated in this phase).
* Latency: CPU wall-clock per move of V2 hypothesis generation and fusion. Network inference is excluded.

## 5. Strata (descriptive; defined from annotations, never used at inference)

* toward camera, y ≥ log 1.05 (= background → foreground);
* away, y ≤ −log 1.05;
* constant depth, |y| < log 1.05;
* moderate enlargement, 1.05 ≤ exp(y) ≤ 1.5;
* large enlargement, exp(y) > 1.5;
* partially occluded destination (amodal mask exists);
* multiple support surfaces (≥ 2 H2 planes);
* truncated source (bounding box touches the image border);
* indoor/outdoor: **not reported**, because ReS has no scene labels and labelling them now, after seeing results, is avoided;
* incorrect segmentation: N/A (annotated masks).

## 6. Corrections made before this registration

* 2026-12-19: the Phase 4 harness labelled 23 of 38 occluded-destination moves with the visible width instead of
  the full extent. Fixed in `extract.py`; labels now equal the released `moves.csv` on all 162 moves. The Phase 4
  smoke numbers are superseded.

## 7. Amendments

### Amendment 1 (2026-12-19): uncertainty calibration. Exploratory and post hoc.

Defined **after** the Phase 5 results showed under-coverage (nominal 95 % → 72 %) and a flat risk–coverage curve.
It changes none of the point predictions and none of the §2 comparisons. Script:
`experiments/v2/calibrate_uncertainty.py`.

* Base predictor: E12, with the configuration chosen per outer fold as in §3.
* Calibration data: for outer fold k, out-of-fold predictions on the 4 training folds (inner leave-one-fold-out,
  the same selected configuration). Outer-fold-k labels are never used.
* U0: the raw posterior sd (as in Phase 5).
* U1, **variance model:** a heteroscedastic Gaussian of the residual e = ŷ − y, with zero mean and
  log var = w·φ. The features φ are:
  * log posterior sd;
  * sd of the raw hypothesis values (cue disagreement);
  * number of hypotheses;
  * winning-cluster probability;
  * number of alternative clusters;
  * adv and bbox_h;
  * truncated;
  * number of planes.
  These are all inference-time quantities.
* U2, **normalised split-conformal:** the interval is ŷ ± q·σ̂, where σ̂ comes from U1 and q is the
  ⌈(n+1)(1−α)⌉-th smallest |e|/σ̂ among the calibration residuals, for α = 0.2 and 0.05.
* Metrics:
  * coverage at 80 % and 95 %;
  * mean interval width (log units);
  * Gaussian NLL (U0, U1);
  * AURC, with moves ordered by σ̂;
  * risk at 50 % coverage.
  References: oracle AURC (ordered by the true |e|) and random AURC (= mean |e|).
* Comparison: U1 − U0 in AURC, with pair-cluster bootstrap 95 % CI (10,000 resamples, seed 0). It is descriptive;
  no correction for multiplicity.

### Amendment 2 (2026-12-19): corrections after an external review. Post hoc, exploratory.

An external review of commit `9669eda` reported three implementation defects. All three were reproduced here before
this amendment was written:

1. The H23 hypothesis lacked the two gate features, so the gate rejected all 142 H23 hypotheses. c3 and c5 never
   used H23, although §3 and the manuscript say they do.
2. Dropping an object on its own contact (q = c) changed its scale by more than 1 % in 139 of 162 moves (range
   0.861–1.045). All raw hypotheses are exactly 0 there; the drift comes from the learned offsets and the prior mean.
3. `Calibrator.fit` fitted the variance model (U1) and the conformal scores (U2) on the same residuals. This
   voids the split-conformal guarantee claimed in Amendment 1.

The review also showed, and this amendment confirms, that compression and residual variation explain similar shares
of the raw H1 squared error: 47.6 % and 49.7 %, with mean bias 2.7 %. The wording "dominant error" is therefore
withdrawn.

**Corrections:**
* **A2.1:** H23 receives the same `horizon_dev` and `src_support_q` as the H3 it is built from. The hypotheses are
  re-extracted to `results/hypotheses_res_h3_a2.json`. The registered file is not changed. All other hypotheses
  must be identical, and this is checked.
* **A2.2, identity and continuity:**
  * Let d = max(|Δu|/W, |Δv|/H) be the drag length. The prior mean and every per-type offset b_j are multiplied by
    g(d) = min(1, d/d0), with d0 = 0.05.
  * With all raw hypotheses at 0 for q = c, this gives ŷ = 0 exactly there, and ŷ → 0 continuously as d → 0.
  * d0 was fixed before any amended result was computed, from inputs only: 2 of the 162 ReS drags are shorter
    than 0.05, so ReS accuracy can change only through those 2 moves and through A2.1.
* **A2.3, split calibration:**
  * Within each outer training set, the inner out-of-fold residuals are split by image pair into two halves:
    sorted pair ids, alternating.
  * U1 is fitted on one half, and the conformal scores are computed on the other.
  * The outer fold is never used.

**Analysis.** Every analysis below is labelled post hoc. The registered results in `results/phase5/` remain the
record.
* The full §3 protocol is rerun with nested selection over c1–c6, under A2.1 alone, A2.2 alone, and both.
* Reported for each variant:
  * mean |e|;
  * E12 − E2 with the pair-cluster bootstrap CI;
  * E12(amended) − E12(registered);
  * the configurations chosen;
  * H23 counts: generated, passing the gate, and present in the selected models' observations.
* The identity test (q = c on all 162 moves) and a one-pixel continuity test are run with the deployed estimator.
* Amendment 1's coverage and width are reported under A2.3.
* Script: `experiments/v2/amendment2.py`. Outputs: `results/amendment2/`.

### Amendment 3 (2026-12-19): uncertainty against a constant-width baseline. Post hoc, exploratory.

A second external review (of commit `9f1ed43`) reported that, over 100 pair-grouped calibration assignments, a
constant-width interval was narrower than the learned interval in all 100 at similar coverage. This amendment
specifies how that claim is checked here. It was written and committed before the analysis was run.

**Fixed inputs.** The Amendment 2 "both" variant: `results/hypotheses_res_h3_a2.json`, identity d0 = 0.05, and the
configurations that nested selection chose per outer fold (`results/amendment2/selection.json`). Inner out-of-fold
residuals are computed per outer training set exactly as in Amendment 1. The outer fold is never used.

**Methods compared** (nominal 80 % and 95 %):
* **U2:** Amendment 2's pair-split conformal interval. The learned σ̂ is fitted on one half of the pairs, and the
  normalised scores |e|/σ̂ come from the other half.
* **U3-half:** a constant-width conformal interval ŷ ± q, where q is the conformal quantile of |e| on the same
  scoring half. This uses the same scoring data as U2.
* **U3-all:** the same, but with q taken over all inner residuals. Nothing is fitted, so no split is needed.

**Assignments.** Assignment 0 is Amendment 2's alternation of sorted pair ids. Assignments 1–100 use a random
permutation of the pair ids (numpy default_rng(seed), seeds 1–100) before alternating.

**Reported:**
* median and range of coverage and of mean log width for each method over assignments 1–100;
* the number of assignments in which U3 is narrower than U2, and in which its coverage is at least U2's;
* assignment 0 on its own;
* the number of assignments in which U2's mean width exceeds 3 log units (instability).

**Decision rule.** If U3-half is narrower than U2 in at least 50 of 100 assignments, with median coverage no more than
1 point below U2's, the paper and documentation state that the learned uncertainty does not improve on a constant-width
interval on ReS. The title's claim of "reliability-aware" estimation is then qualified accordingly. Changing the
deployed interval is a separate decision.

Script: `experiments/v2/amendment3.py`. Output: `results/amendment3/`.
