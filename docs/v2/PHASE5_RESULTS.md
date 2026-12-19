# Phase 5 results: ReS evaluation (pre-registered)

* Protocol: `docs/v2/PREREGISTRATION.md`, committed in 182759f, before the first run.
* Script: `experiments/v2/phase5.py`.
* Outputs: `experiments/v2/results/phase5/`. Every number below can be traced to a file there.
* **Scope:** 162 ReS moves, annotated masks, pair-grouped 5-fold CV. These are development-set results: ReS was
  used throughout Phases 1–4 (PREREGISTRATION §0). E8 and E11 were not run (not implemented).

Command:

```bash
PYTHONPATH=. python experiments/v2/phase5.py experiments/v2/results/hypotheses_res_h3.json experiments/v2/results/phase5 --cache /home/user/v2-cache
```

## 1. Protocol A (automatic), all 162 moves (`summary.csv`)

| Arm | mean \|Δlog s\| | MAPE % | MdAPE % | ≤5 % | ≤10 % | ≤20 % | direction |
|---|---|---|---|---|---|---|---|
| E0 fixed | 0.336 | 41.1 | 26.6 | 0.10 | 0.19 | 0.42 | 0.00 |
| E1 raw depth ratio | 0.271 | 31.8 | 17.0 | 0.13 | 0.32 | 0.56 | 0.73 |
| E2 fitted depth (V1) | 0.262 | 31.0 | **14.7** | **0.21** | **0.40** | 0.57 | 0.73 |
| E3 depth + drag (V1) | 0.265 | 30.5 | 16.1 | 0.19 | 0.33 | 0.57 | 0.75 |
| E4 support plane | 0.287 | 31.0 | 18.3 | 0.10 | 0.28 | 0.55 | 0.73 |
| E6 training mean | 0.332 | 38.0 | 25.7 | 0.10 | 0.18 | 0.40 | 0.55 |
| E7 horizon (GeoCalib) | 0.349 | 47.6 | 17.8 | 0.15 | 0.30 | 0.52 | 0.73 |
| E8 depth-layer reprojection | not run | | | | | | |
| E9 equal-weight fusion | 0.267 | 29.6 | 16.8 | 0.15 | 0.33 | 0.57 | 0.78 |
| E10 adaptive fusion (a-priori config) | 0.293 | 31.7 | 21.1 | 0.14 | 0.25 | 0.48 | 0.78 |
| E11 joint segmentation | not run | | | | | | |
| E12 V2, nested-CV selected | **0.243** | **26.8** | 16.3 | 0.20 | 0.35 | **0.59** | 0.78 |

Direction accuracy counts only moves with |y| ≥ log 1.05.

## 2. Pre-registered comparisons (`contrasts.csv`)

Values are the difference in mean |Δlog s|, with pair-cluster bootstrap 95 % CI (10,000 resamples, seed 0).

| | Comparison | Δ | 95 % CI | p (Holm) |
|---|---|---|---|---|
| **Primary** | E12 − E2 | −0.019 | [−0.044, +0.005] | 0.125 |
| Secondary | E10 − E9 | +0.026 | [−0.003, +0.055] | 0.080 |
| Secondary | E12 − E1 | −0.028 | [−0.052, −0.005] | 0.058 |
| Secondary | E12 − E3 | −0.022 | [−0.046, −0.001] | 0.078 |
| Secondary | E7 − E1 | +0.078 | [+0.009, +0.161] | 0.067 |

**The primary hypothesis is not supported.** E12 has the lowest mean log error, but its CI against the fitted depth
model includes 0. E2 is better on MdAPE (14.7 vs 16.3) and on hits within 10 % (0.40 vs 0.35). E12's gain comes from
fewer large errors, not from more accurate typical moves. After Holm correction no secondary comparison is
significant. The unadjusted CIs show E12 ahead of E1 and E3, and E7 behind E1.

Nested selection (`selection.json`): H1+H2 without gain was chosen in 3 folds, and all cues without gain plus the
H3 gate in 2. No configuration with gain inversion was ever chosen.

## 3. Negative findings

1. **The a-priori principled estimator (E10: gain inversion shrunk toward 1, all cues, gate) is worse than simple
   equal weighting (E9) and worse than E2.** Inverting the compression x ≈ βy amplifies noise more than it removes
   bias at this sample size. This contradicts the Phase 3 expectation. What works is fusion that leaves the gain at
   1 and only learns offsets and variances.
2. **The uncertainty is not calibrated.** Nominal 95 % intervals cover 72 % (E12) and 75 % (E10) of moves; nominal
   80 % intervals cover 57 % and 53 %. The risk–coverage curves are almost flat: E12 risk is 0.233 at 25 % coverage
   vs 0.243 at 100 % (`risk_coverage.csv`). The posterior sd hardly ranks the errors, so **abstention brings no
   useful selective accuracy on ReS**.
3. **The horizon rule on its own (E7) is worse than raw depth.** Its median is close, but some moves have very
   large errors (MAPE 47.6 %) where the object does not rest on the ground plane.
4. **Large enlargement (> 1.5×, n = 13) is unsolved.** Every automatic arm has mean |Δlog s| between 0.51 and
   0.57. Fusion does not help, because all depth-based cues share the same compression.
5. On constant-depth moves (n = 16), fixed size is best (0.034). Every estimator adds noise there.

## 4. Strata (`strata.csv`, mean |Δlog s|, descriptive)

| Stratum | n | E0 | E1 | E2 | E3 | E7 | E9 | E10 | E12 |
|---|---|---|---|---|---|---|---|---|---|
| toward camera | 65 | 0.327 | 0.247 | **0.236** | 0.253 | 0.345 | 0.255 | 0.307 | 0.243 |
| away | 81 | 0.402 | 0.316 | 0.311 | 0.294 | 0.347 | 0.282 | 0.292 | **0.258** |
| constant depth | 16 | **0.034** | 0.139 | 0.115 | 0.172 | 0.373 | 0.243 | 0.243 | 0.160 |
| moderate enlarge | 52 | 0.209 | 0.183 | **0.156** | 0.181 | 0.287 | 0.183 | 0.242 | 0.172 |
| large enlarge | 13 | 0.800 | **0.506** | 0.559 | 0.540 | 0.577 | 0.544 | 0.570 | 0.530 |
| occluded destination | 38 | 0.375 | 0.305 | 0.298 | 0.269 | 0.274 | 0.270 | 0.275 | **0.266** |
| multiple surfaces | 73 | 0.394 | 0.327 | 0.320 | 0.321 | 0.474 | 0.322 | 0.327 | **0.280** |
| truncated source | 18 | 0.514 | 0.449 | 0.450 | 0.422 | **0.405** | 0.422 | 0.433 | 0.420 |

What E12 adds is concentrated on **away** moves (0.258 vs 0.311 for E2) and moves with **multiple support surfaces**
(0.280 vs 0.320). That is where the plane hypotheses and the surface mixture are meant to help. Toward-camera and
moderate-enlargement moves are slightly worse than E2. These are descriptive strata with small n and no CIs, so they
generate hypotheses only.

Not reported:
* indoor/outdoor: no scene labels;
* incorrect segmentation, segmentation IoU and joint success: annotated masks;
* contact error and 3D translation error: no measured ground truth;
* occlusion P/R/F1 and PSNR/SSIM/LPIPS: rendering is not evaluated.

## 5. Protocol B (foreground intent given; 58 moves with growth > 1.1; `protocol_b.csv`)

| Arm | mean \|Δlog s\| | MdAPE % | ≤10 % |
|---|---|---|---|
| E0 fixed | 0.357 | 25.5 | 0.00 |
| E1 raw depth | 0.270 | 16.1 | 0.28 |
| E2 fitted depth | 0.259 | 14.6 | 0.34 |
| E3 depth + drag | 0.274 | 15.2 | 0.24 |
| E5 foreground-conditioned (V1) | 0.195 | 10.8 | 0.48 |
| E6 growth prior (V1) | 0.196 | 9.6 | 0.52 |
| E10 (automatic) | 0.330 | 26.5 | 0.19 |
| E12 (automatic) | 0.264 | 15.9 | 0.29 |

Contrasts:
* E5 − E2 = −0.064 [−0.105, −0.025]
* E6 − E2 = −0.064 [−0.118, −0.010]
* E12 − E2 = +0.004 [−0.034, +0.036]
* **E12 − E6 = +0.068 [+0.005, +0.126]**

The rows for E0–E3 and E5/E6 reproduce the V1 foreground table (Phase 1 audit). Knowing the intent is worth more
than any automatic cue on this subset: a constant growth prior beats V2 significantly. The automatic arms cannot
use the intent, so this compares protocols, not a fault of V2. It does mean V2 brings no gain on foreground moves.

## 6. Latency (`latency.json`)

Measured in a cloud Linux container (x86_64), **not Apple Silicon**:
* V2 hypothesis generation: median 9.3 ms per move (p95 13.0 ms);
* fusion: 0.09 ms.

Depth-network, GeoCalib and segmentation inference are excluded. GeoCalib took 196 s for 162 photos on this CPU
(Phase 4), so in this setting the horizon cue costs more than everything else.

## 7. Power for the new dataset

Observed sd of the per-move paired difference (E12 − E2): 0.143. Design effect from pair clustering: 1.43. For
80 % power at two-sided α = 0.05, the number of moves needed is:

* about **2,300** for Δ = 0.01;
* about **570** for Δ = 0.02 (the size observed here);
* about **260** for Δ = 0.03.

So ReS (162) is underpowered for an effect of the size observed. The brief's 2,000–5,000-move target is enough to
detect Δ ≈ 0.01 overall. It also gives enough moves per stratum (≥ 300 large-enlargement moves at 15 %) to test the
stratum effects seen in §4.

## 8. What these results support

* **Supported, as development evidence:** compatibility-clustered fusion of depth-ratio and support-plane
  hypotheses, with gain fixed at 1, lowers mean log error vs raw depth (unadjusted CI below 0). The gain is
  concentrated on away moves and moves with multiple surfaces.
* **Not supported:** an improvement over V1's fitted depth model (primary); the benefit of compression inversion;
  calibrated uncertainty and useful abstention; any automatic gain on large enlargements; any benefit of the
  horizon cue on ReS.
* **Next steps:**
  * calibrate the variances (for example, scale the posterior variance on inner folds);
  * test a better depth model or an MPI cue for large moves;
  * collect the controlled dataset (`DATASET_PROTOCOL.md`) for confirmatory testing, with this analysis plan
    frozen in advance.

## 9. Amendment 1: uncertainty calibration (post hoc, exploratory)

* Spec: PREREGISTRATION.md, Amendment 1. Its commit precedes the results.
* Script: `experiments/v2/calibrate_uncertainty.py`. Outputs: `experiments/v2/results/phase5_calibration/`.
* Point predictions are unchanged (E12, mean |Δlog s| 0.243). Calibrators were fitted on inner out-of-fold
  residuals only.

| | 80 % cov. | 95 % cov. | width 80 % | width 95 % | NLL | AURC | risk @ 50 % |
|---|---|---|---|---|---|---|---|
| U0 raw posterior sd (Phase 5) | 0.57 | 0.72 | 0.39 | 0.60 | 4.71 | 0.258 | 0.227 |
| U1 learned variance model | **0.78** | 0.88 | 0.89 | 1.36 | 6.04 | 0.237 | 0.220 |
| U2 normalised conformal | **0.77** | **0.88** | 0.86 | 1.51 | — | (as U1) | (as U1) |
| reference: random order | | | | | | 0.243 | |
| reference: oracle order | | | | | | 0.085 | |

Widths are in log units. AURC U1 − U0 = −0.021 [−0.077, +0.037].

### Findings

1. **Coverage is largely fixed at 80 %** (0.57 → 0.77–0.78). It is **still short at 95 %** (0.72 → 0.88). The honest
   intervals are wide: a 95 % interval spans 1.4–1.5 log units, about ×4.
2. **The ranking is not fixed.** The Spearman correlation between |e| and the predicted sd is 0.058 (U0) and 0.054
   (U1). U0's AURC was slightly *worse* than random ordering. U1 is about the same as random, and its improvement
   over U0 has a CI that includes 0. **On ReS, no inference-time feature tried here predicts which moves will
   fail**, so abstention cannot raise accuracy.
3. U1's NLL is worse than U0's even though its coverage is better. Five moves account for 94 % of its summed NLL:
   the log-linear variance model extrapolates to sd = 0.011 for some moves that have large errors (|z| up to 42).
   Heavy-tailed residuals break the Gaussian likelihood. The conformal interval (U2) does not depend on it.
4. Interpretation: about half of the ReS error is the depth compression that all cues share (FORMULATION §3), which
   none of the per-move features can see (Amendment 2 withdrew the earlier word "dominated"; see §11). Better ranking needs an independent signal: a second depth model, an
   MPI or a learned failure detector. More tuning of the variance model on ReS would only overfit.

**Recommendation:** use U2 (conformal) intervals for reporting and in the frontend. Do not claim selective
prediction or abstention gains. Re-test calibration on the new dataset.

## 10. Robustness to the RANSAC seed (added in Phase 6)

Re-running the whole Phase 5 protocol under four other plane-detection seed schemes gives E12 mean errors of
0.246, 0.249, 0.246 and 0.256, against 0.243 here. The primary comparison stays non-significant in every case.
The Phase 5 seed was the most favourable of the five, so **E12's point estimate above is optimistic by about
0.005–0.013**. Details are in `docs/v2/PHASE6_ONDEVICE.md` §5.

**Correction (19 December 2026).** The E12 − E3 difference in `contrasts.csv` is −0.02246, which rounds to −0.022. This table and manuscript V2.0 printed −0.023. The interval and p-value were correct.

## 11. Amendment 2: corrections after an external review (post hoc, exploratory)

Specification: `docs/v2/PREREGISTRATION.md`, Amendment 2, committed before any amended result was computed.
Script: `experiments/v2/amendment2.py`. Outputs: `experiments/v2/results/amendment2/`. The registered results above
remain the record; a rerun without corrections reproduces `results/phase5/predictions.csv` exactly.

Three defects were reproduced and corrected:
* **A2.1, H23 gate.** H23 lacked the gate features, so the gate rejected all 142 H23 hypotheses: c3 and c5 never
  used H23. After the fix, 54 pass the gate and 22 are used on held-out moves.
* **A2.2, identity.** A drop on the object's own contact changed its scale by more than 1 % in 139 of 162 moves
  (0.861–1.045). The prior mean and offsets are now scaled by min(1, d/0.05).
* **A2.3, calibration.** The variance model and the conformal scores were fitted on the same residuals. They now use
  disjoint halves of the image pairs.

| Variant | E12 mean abs log error | E12 − E2 [95 % CI] | E12 − registered E12 [95 % CI] | H23 used |
|---|---|---|---|---|
| registered | 0.2426 | −0.019 [−0.044, +0.005] | — | 0 |
| A2.1 | 0.2435 | −0.018 [−0.043, +0.006] | +0.0009 [−0.0003, +0.0021] | 22 |
| A2.2 | 0.2427 | −0.019 [−0.044, +0.005] | +0.0001 [+0.0000, +0.0002] | 0 |
| both | 0.2436 | −0.018 [−0.043, +0.006] | +0.0009 [−0.0002, +0.0022] | 22 |

The chosen configurations are the same in every variant (c1, c3, c1, c3, c1). The primary conclusion is unchanged.
Adding H23 makes E12 slightly worse.

**Identity and continuity** (deployed estimator; `identity.json`):

| Test | Registered estimator | Amended estimator |
|---|---|---|
| q = c, scale changed > 1 % | 139 / 162 | **0 / 162** (exactly 1) |
| one-pixel drag, changed > 1 % | 539 / 648 | 137 / 648 (max 45 %) |
| one-pixel drag, without other-surface H2 (diagnostic) | 539 / 648 | 47 / 648 (max 9.2 %) |

**Open defect.** Continuity is not achieved. H2 hypotheses for a surface other than the source's jump at depth edges
beside the contact. This is reported, not tuned away; a fix needs a further amendment.

**Calibration under A2.3:**

| Variant | Procedure | 80 % coverage | 95 % coverage | 80 % width | 95 % width | Scores per fold |
|---|---|---|---|---|---|---|
| registered | Amendment 1 (reused residuals) | 0.772 | 0.883 | 0.862 | 1.507 | 126–131 |
| registered | A2.3 split | 0.765 | 0.951 | 0.887 | 2.252 | 63–68 |
| both | A2.3 split | 0.765 | 0.957 | 0.875 | 2.306 | 63–68 |

Widths are in log units: a 95 % interval now spans about ×9.5.

**Error decomposition** (raw H1, `decomposition.json`): β = 0.420. Compression accounts for 47.6 % of the mean squared
error, residual variation for 49.7 % and mean bias for 2.7 %.

**Deployed estimator.** It was refitted with Amendment 2 (`fit_artifact.py --amendment2`). It now chooses c1
(0.2416 vs 0.2422 for c3). The registered artefact is kept as `experiments/v2/results/v2_estimator_registered.json`.

## 12. Amendment 3: learned versus constant-width intervals (post hoc, exploratory)

Specification: `docs/v2/PREREGISTRATION.md`, Amendment 3, committed before the run. Script:
`experiments/v2/amendment3.py`. Output: `experiments/v2/results/amendment3/`. A second external review reported the
effect; this is an independent check.

The table covers 100 random pair-to-half assignments, on the Amendment 2 "both" variant:

| Interval | 95 % coverage, median (range) | 95 % mean log width, median (range) | 80 % coverage | 80 % width |
|---|---|---|---|---|
| U2: learned σ̂, split conformal | 0.944 (0.895–0.988) | 2.94 (1.95–3010) | 0.802 | 1.01 |
| U3-half: constant width, same scoring half | 0.957 (0.920–0.969) | 1.79 (1.36–2.03) | 0.809 | 0.76 |
| U3-all: constant width, all inner residuals | 0.957 | 1.78 | 0.809 | 0.75 |

* U3-half is narrower than U2 in 100 of 100 assignments at 95 % (98 at 80 %). Its coverage is at least U2's in 76
  (64 at 80 %).
* U2's width exceeds 3 log units in 45 assignments, because the log-linear variance model extrapolates.
* **The pre-specified decision rule is met.** On ReS the learned uncertainty does not improve on a constant-width
  interval.
* **Decision (19 December 2026, by the author):** the deployed app now uses U3-all, a constant-width interval:
  ŷ ± 0.38 at 80 % and ŷ ± 0.84 at 95 % (`studio_assets/v2_estimator.json`, `fit_artifact.py --constant-interval`).
