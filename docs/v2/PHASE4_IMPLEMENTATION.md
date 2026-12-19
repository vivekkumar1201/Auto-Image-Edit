# Phase 4: implementation status

> **Superseded numbers (2026-12-19).** Every smoke number in this file used a wrong label for 23 of the 38
> occluded-destination moves: the visible destination width instead of the full (amodal) extent that V1 uses. The
> label is fixed in `extract.py` and now matches the released `moves.csv` exactly. The tables below are kept for
> the record and must not be cited. The corrected evaluation is in `docs/v2/PHASE5_RESULTS.md`.

All numbers here come from a **smoke run**. It checks that the harness works and that nothing leaks.
They are not the Phase 5 results: the configurations were not pre-registered, and only the annotated masks are used.

## What is built

| Module | Content | Formulation ref. |
|---|---|---|
| `geometry/support.py` | Robust inverse-depth plane fit (Cauchy IRLS, covariance in pixel units). Sequential RANSAC for up to 3 planes. Vanishing-line scale `line_scale` with delta-method variance. Constrained line fusion. | Props 1–3, Eq. 4–5 |
| `geometry/horizon.py` | Ground line from GeoCalib roll, pitch and focal length (GeoCalib's gravity convention), with a propagated covariance. | Cor. 1 |
| `translation_v2/hypotheses.py` | H1 is the contact-depth ratio, excluding the mask. H2_k is the scale per plane: the same plane uses the line rule, a different plane uses the cross rule. The source plane is always continued to the drop point. H3/H23 use the horizon. Context features are taken from the image only. | §4 |
| `translation_v2/reliability.py` | Heteroscedastic linear-Gaussian model (alternating WLS and Newton steps). | Eq. 6–7 |
| `translation_v2/fusion.py` | Bayesian inversion x = βy + b. Gaussian-product fusion within compatible surfaces. Mixture across surfaces with an outlier term. Abstains on low probability or a large sd. | Eq. 8–10 |
| `translation_v2/estimator.py` | Fits the prior, the per-type observation models and the variance models on training folds only. | §5 |
| `experiments/v2/` | Depth cache (`prepare_depth.py`, checked against the released scales: max |Δlog| = 0), extraction (`extract.py`), 5-fold harness (`evaluate.py`). | — |

The destination truth is used only as the label y. `extract.py` stores labels separately from the hypotheses, and `test_v2_harness.py::test_labels_not_in_hypotheses` checks this.
The drop point q is the bottom centre of the annotated destination. This is the declared ReS protocol input, the same as for V1.

## Smoke run (ReS, 162 moves, 5 pair-grouped folds, annotated masks)

Command: `PYTHONPATH=. python experiments/v2/evaluate.py experiments/v2/results/hypotheses_res.json experiments/v2/results/smoke_res.csv`

| Method | mean \|Δlog s\| | median APE % | within 10 % |
|---|---|---|---|
| E0 fixed (s = 1) | 0.355 | 27.2 | 31 |
| E1 raw depth ratio (released symmetric) | 0.288 | 17.9 | 50 |
| E2 depth fit through origin (CV) | 0.281 | 17.1 | 59 |
| E6 training-mean constant | 0.347 | 24.8 | 35 |
| E9 equal-weight H1/H2 mean | 0.274 | 18.0 | 52 |
| V2 prior only | 0.304 | 19.9 | 45 |
| V2 H1, Bayesian inversion | 0.299 | 19.7 | 42 |
| V2 H1, homoscedastic | 0.296 | 19.8 | 40 |
| V2 H1+H2, Bayesian inversion | 0.317 | 22.7 | 39 |
| V2 H1+H2, no gain (x − y = b) | 0.256 | 18.1 | 55 |

Pair-bootstrap 95 % CIs (10,000 resamples, seed 0) on differences in mean |Δlog s|:

- V2 H1+H2 no-gain − E2: **−0.025 [−0.048, −0.002]**
- V2 H1 (inversion) − E2: +0.018 [−0.019, +0.055]
- V2 H1+H2 − V2 H1: +0.018 [−0.008, +0.045]
- V2 prior only − E6: −0.043 [−0.087, +0.005]

### Reading (negative findings included)

1. **The full Bayesian inversion does not beat the simple depth fit.** Dividing by β ≈ 0.42 amplifies observation noise. The prior is not strong enough to pay for this. Adding H2 under inversion makes things worse, not better. This is evidence against the Phase 3 claim that inverting the compression is the right estimator at this sample size.
2. The best variant fuses H1 and H2 **without** gain calibration. It is significantly better than E2, but only by a small margin. It was chosen after seeing these results, so it is a hypothesis for Phase 5, not a finding.
3. The image-only context prior has weak skill over a constant. Its CI includes 0.
4. **Leakage check (`--shuffle 0`, training labels permuted):** prior only 0.352 vs E6 0.347, so the prior has no skill once labels are shuffled. V2 H1 falls back to the prior because β̂ < 0.05. The no-gain variant still scores 0.275. That comes from using the raw observations directly (E1 needs no training and scores 0.288); it is not label leakage.

### Consequences for Phase 5

- Pre-register these comparisons before running them: no-gain fusion vs E2, and shrunk-gain (β estimated with a prior centred at 1) vs full inversion.
- ReS has only 13 large moves, so the power analysis (about 49 per stratum) still calls for an additional dataset.

## Horizon cue H3/H23 (GeoCalib, added after install was approved)

- `experiments/v2/calibrate.py` runs GeoCalib with its v1.0 pinhole weights from the GitHub release. Each photo is used at 384 px, the same pixel frame as the depth. Output: `results/geocalib_res.json`, 162 photos in 196 s on CPU. On p1_1 the line passes through the floor's vanishing region (checked visually).
- `extract.py --horizons` writes `results/hypotheses_res_h3.json`. H3 is present for 144 moves; for the other 18 the contact point lies on or above the horizon. H23 is present for 142. H1 and H2 do not change (a test checks this).
- On its own, H3 is worse than depth: mean |err| 0.379 vs 0.286 for H1 on the same 144 moves. The medians are close (0.190 vs 0.183), so the gap comes from the tail. That fits objects resting on tables, which the ground-plane assumption does not cover.

| Method (smoke, `results/smoke_res_h3.csv`) | mean \|Δlog s\| | median APE % | within 10 % |
|---|---|---|---|
| V2 H1+H2, no gain | 0.256 | 18.1 | 55 |
| V2 H1+H3, no gain | 0.279 | 18.9 | 48 |
| V2 H1+H2+H3+H23, no gain | 0.274 | 18.7 | 48 |
| V2 H1+H2+H3+H23, Bayesian inversion | 0.332 | 25.4 | 38 |

Pair-bootstrap CIs:
- all cues, no gain − H1+H2, no gain: **+0.018 [+0.003, +0.042]**. Adding the horizon makes things significantly worse.
- H1+H3, no gain − E1: −0.009 [−0.035, +0.017].
- all, inversion − all, no gain: +0.057 [+0.023, +0.091].

The shuffled-label check gives the same picture as before: the prior has no skill.

**Negative finding:** with the current outlier mixture, the horizon cue does not help on ReS. Most ReS objects are on furniture, so H3 often describes the wrong surface. The surface clustering does not reject it reliably. For Phase 5, a support-surface test is needed (for example, H3 counts only when the source plane is compatible with the ground line) before H3 is fused.

## MobileSAM (installed, smoke only)

MobileSAM `vit_t` (weights from the clone) was run with box prompts on 5 photos: mean IoU 0.893 against the annotated masks, 0.73 s per image on CPU. **The boxes came from the annotated masks**, so this only shows that the tool runs. It is not an automatic segmentation result. Stage D (click → candidate masks → joint selection) is still to be implemented.

## Blocked

- **Stage D:** the tools are installed, but the stage is not implemented yet. Until it is, every result uses annotated masks, and that is stated wherever a result appears.
- Defects 2 and 4–7 need `size-translation-and-click-ranker.patch`, which has not been received.
