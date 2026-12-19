# Phase 3: Mathematical formulation (V2)

Date: 2026-12-19 · Status: **proposed**. Identities are checked numerically in `test_formulation_v2.py`
(11 tests); empirical statements come from released ReS rows (`experiments/audit_v2/`). No component below has been
implemented or benchmarked yet.

Working title, revised after Phase 2: **Reliability-Aware Support Hypotheses for Apparent-Scale Inference in
Single-Image Object Relocation.** "Geometric hypothesis fusion" is kept as the mechanism, not the headline: Phase 2
showed that the individual hypotheses are prior art, and the evidence below shows that the dominant error is
compression rather than noise. *(Amended 19 December 2026, Amendment 2: compression and residual variation explain
similar shares of the raw error, 47.6 % and 49.7 %; "dominant" is withdrawn. See `PHASE5_RESULTS.md` §11.)*

---

## 1. Setting and assumptions

Input: one RGB image I (H × W), a selected object (mask M), and a destination pixel q chosen by the user.
Output: apparent scale s and a rendered composite; optionally a 3D translation Δ.

| ID | Assumption | Consequence if violated |
|---|---|---|
| A1 | Pinhole camera K, stationary | Camera-motion pairs (e.g. video data) mix in viewpoint change |
| A2 | Rigid object, pure translation, no rotation | Pose change alters silhouette width (ReS README caveat) |
| A3 | Object rests on a support surface at contact c_s (bottom centre of mask bbox) and lands on a support at q | Floating, hanging or truncated objects (Phase 1 broom failure) |
| A4 | Object depth extent δZ ≪ Z (fronto-parallel approximation) | Planar-cutout error, Prop. 4 |
| A5 | Each support surface is locally planar | Curved or stepped supports need several planes |

Notation: p̃ = (u, v, 1)ᵀ are homogeneous pixels; Z(p) is depth along the optical axis; y = log s is the target
log-scale, with ŷ the estimate.

## 2. What a single photograph determines

**Apparent scale.** Under A1–A4 a translated object's image scales about its contact by

  s = Z_s / Z_t,  Z_s = Z(c_s),  Z_t = depth of the contact after the move.   (1)

**Identifiability.** The drop q fixes only the ray r(q) = K⁻¹q̃. Z_t is the depth at which that ray meets the
*intended support*. Write H(q) for the set of support surfaces the ray meets, ordered front to back (an occluder top,
a table, the floor behind it). Then

  s ∈ { Z_s / Z_t^(h) : h ∈ H(q) },   (2)

so s is identifiable from (I, M, q) **iff |H(q)| = 1 or the user's intent selects h**. This is the formal statement
of limitation 4 in the brief ("one destination pixel may represent multiple physical surfaces").

**Invariances.** s is invariant to K and to any global rescaling of depth (Z → cZ). The physical displacement
Δ = Z_t K⁻¹q̃ − Z_s K⁻¹c̃_s additionally needs K and metric scale. Since metric-depth failures are dominated by
global scale errors (Jiang et al., arXiv:2611.20518), *apparent scale is far better determined than physical
translation*. We report the two separately and never present Δ as validated on ReS, which has no 3D ground truth.

## 3. Support surfaces: one hypothesis, two estimators

**Proposition 1 (inverse depth is affine on a plane).** For a plane nᵀX = d and X = Z K⁻¹p̃,

  1/Z(p) = λᵀp̃,  λ = K⁻ᵀn / d.   (3)

*(test_prop1)* This is the model `translation.fit_strip` already fits, and the justification for the brief's H2.

**Proposition 2 (scale needs only the support's vanishing line).** If c_s and q lie on the same plane, then

  s = λᵀq̃ / λᵀc̃_s,   (4)

which is invariant to rescaling λ. λᵀp̃ = 0 is the plane's vanishing line, so s is the ratio of the signed distances
of q and c_s to that line *(test_prop2, test_cor1_tilted)*. Requires λᵀq̃ > 0 and λᵀc̃_s > 0 (both below the
vanishing line).

**Corollary 1 (the horizon rule is a special case).** For a level camera and a horizontal ground plane, λ ∝ (0, 1, −v_h),
and (4) reduces to the brief's H3, s = (v_t − v_h)/(v_s − v_h) *(test_cor1_level)*. With camera tilt or roll the
correct generalisation is the distance to the tilted vanishing line, not to an image row.

**Consequence for the architecture.** H2 (plane fitted to predicted depth) and H3 (horizon from calibration, e.g.
GeoCalib with uncertainty) are **not independent hypotheses about different things**. They are two estimators of
the same line λ, up to scale. They should be fused *in line space* (a 2-DoF quantity after normalisation), weighted by
their covariances, before (4) is evaluated. H3 is applicable only to ground-plane supports; H2 applies to any
visible support. Precedents: Criminisi et al. (vanishing-line measurement), Hoiem et al. (horizon), PhyScale (horizon
with fixed camera height). The *fusion* of a depth-fitted plane with a calibrated horizon, with uncertainty, is what we
must test for novelty and benefit.

**Uncertainty of (4) (delta method).** With Σ_λ the covariance of the weighted least-squares fit,

  Var(log s) ≈ gᵀ Σ_λ g,  g = q̃ / λᵀq̃ − c̃_s / λᵀc̃_s.   (5)

*(test_delta_method)* This first-order formula holds only while the relative error of λᵀp̃ is small. It degrades as
either point approaches the vanishing line: a far destination, or a source near the horizon. That is where the
estimator should abstain.

## 4. The dominant error is compression, not noise (empirical, ReS)

> **Amendment 2 (19 December 2026).** The title overstates the finding. Compression is real (β = 0.42), but the
> exact decomposition of the raw H1 mean squared error gives compression 47.6 %, residual variation 49.7 % and mean
> bias 2.7 % (`experiments/v2/results/amendment2/decomposition.json`). The original text is kept below unchanged.

Phase 1 found systematic under-enlargement. Phase 3 tests two explanations on the 162 annotated moves, using x = log
of the symmetric depth ratio and y = log of the annotated width ratio (`experiments/audit_v2/heteroscedasticity.py`):

| Hypothesis | Prediction | Result |
|---|---|---|
| **Correlation decay**: depth errors are spatially correlated, so they cancel less on long drags | \|x − y\| grows with drag length \|Δv/H\| | **Rejected**: Spearman 0.05, 95% CI [−0.15, 0.25] |
| **Compression**: predicted depth contrast is compressed | Cov(y, x − y) < 0; x ≈ βy with β < 1 | **Supported**: β = Cov(x, y)/Var(y) = **0.42, 95% CI [0.24, 0.56]**; Spearman(\|x − y\|, \|y\|) = 0.51 |

**Proposition 3 (power-law depth distortion).** If predicted depth satisfies Ẑ = e^c Z^β, then
log(Ẑ_s/Ẑ_t) = β·log(Z_s/Z_t) exactly, whatever c is *(test_prop3)*. A global scale error (β = 1, c ≠ 0) cancels; a
contrast error (β ≠ 1) does not. This is the mechanism that would produce the observed slope. Other mechanisms
(contact patches reading the wrong surface; object-boundary bleeding) also produce β < 1. Separating them is a Phase 5
ablation (H3 does not use depth contrast, so if it is valid it should show β ≈ 1).

**Why a global calibration cannot fix this.** Model y | d ~ N(m₀, τ²(d)) and x | y ~ N(βy, σ_η²). The posterior-mean
slope is

  k(d) = β τ²(d) / (β² τ²(d) + σ_η²).   (6)

*(test_gaussian_fusion)* Because the spread of true scale changes τ²(d) grows with drag length, the optimal slope
*varies by move*: shrink when the expected change is small relative to the noise, expand towards 1/β when it is large.
A single coefficient (a = 0.57–0.86 in the current fits) is necessarily too small for large moves and too large for
small ones, which is what Phase 1 observed. With σ_η² = 0.075 and per-tercile τ² estimated on the same data, (6)
predicts slopes 0.47 and 1.14 for the middle and longest drag terciles, against 0.49 and 1.09 observed. It **fails for
the shortest tercile** (0.52 predicted vs −0.24). All of this is in-sample and exploratory; held-out validation is
required.

## 5. Proposed estimator

### 5.1 Hypotheses (Stage B)

Each hypothesis i returns an observation x_i of y, a gain β_i, an offset b_i and a variance σ_i²:

| ID | Observation x_i | σ_i source | Validity gate |
|---|---|---|---|
| H1 direct depth | log Ẑ(c_s) − log Ẑ(q), robust patch medians | patch MAD; model σ map (UniDepthV2 output or GNLL-tuned DAv2) | q not on a depth edge |
| H2_k support plane k | log of (4) with λ fitted to strip samples of plane k (multi-plane RANSAC + IRLS) | (5) with Σ_λ from the IRLS fit | positive margins; residual inliers ≥ τ_in |
| H3 horizon | log of (4) with λ from calibrated gravity and focal (GeoCalib) | GeoCalib covariance propagated by (5) | ground-supported contact at both ends |
| H2⊕H3 fused line | log of (4) with the covariance-weighted line combination | (5) with the fused Σ | as H2 ∩ H3 |
| H_prior | — (enters as the prior N(m₀(d), τ²(d))) | fitted on training folds | always |

H5 (depth-layer reprojection) is **not** a scale hypothesis: by Prop. 5 below it reproduces (1) with quantisation
error, so it can only add error to s (Phase 1 manuscript Table 4). It is kept for visibility and compositing only.

### 5.2 Calibrated reliability (Stage C)

Per-hypothesis gains and offsets (β_i, b_i) and log-variance models

  log σ_i² = w_iᵀ φ_i   (7)

are fitted on training folds by heteroscedastic Gaussian NLL. Features φ_i: margin to the vanishing line, plane
residual, strip agreement, depth-edge proximity at q and c_s, contact visibility, mask stability, normalised drag
and \|x_i\|. Only **training-fold** data is used, with pair-grouped nested CV.

### 5.3 Fusion, alternatives and abstention

1. **Compatibility.** Hypotheses i and j are compatible if |x_i/β_i − x_j/β_j| ≤ z·√(σ_i²/β_i² + σ_j²/β_j²).
   Compatible sets form clusters C_h, each corresponding to one support surface h ∈ H(q).
2. **Within a cluster** (Gaussian product with the prior):

   precision_h = 1/τ² + Σ_{i∈C_h} β_i²/σ_i²,  μ_h = [m₀/τ² + Σ_{i∈C_h} β_i (x_i − b_i)/σ_i²] / precision_h.   (8)

3. **Across clusters**: the posterior is a mixture Σ_h π_h N(μ_h, 1/precision_h), with π_h from a learned gate on
   φ (softmax). Physically incompatible surfaces are **never averaged**.
4. **Decision**: output μ_ĥ of the most probable cluster; offer the runner-up as an alternative when π_2 > π_min;
   **abstain** (ask the user to tap the surface) when max π_h < π_min or the posterior sd > σ_max. Thresholds are
   chosen on training folds to meet a target risk; we report the full risk–coverage curve.

**Special cases** (each is a required baseline, so the comparison is nested):

| Setting | Recovers |
|---|---|
| τ → ∞, one hypothesis, β = 1 | raw depth ratio (E1) |
| σ_i homoscedastic, one hypothesis | the current global fit, a = k (E2) |
| σ_i → ∞ for all i | constant prior m₀ (E6) |
| w_i ∝ 1/σ_i², no clusters | inverse-variance weighting = softmax with g_i = −log σ_i² *(test_gaussian_fusion)* (E9/E10) |
| hard argmax over π_h | discrete hypothesis selection |

### 5.4 Prior and protocols

- **Automatic protocol** (the default claim): m₀(d) and τ²(d) depend only on the drag geometry
  (normalised Δu, Δv and bbox size). No intent and no ground-truth direction.
- **Intent protocol** (reported separately): the user states "toward camera". The prior becomes N(m₀, τ²) truncated
  to y > 0, as in the existing `translation.conditioned`. The Phase 1 grouping by true ratio > 1.1 is **outcome
  selection** and is reported only as an upper bound.

## 6. Joint segmentation and translation (Stage D)

Candidate masks M_j (MobileSAM point and box candidates) change c_s, Z_s and the contact visibility. With ranker
probabilities p(M_j) = softmax(score_j / T), with T fitted on training folds, we marginalise:

  p(y | I, q) = Σ_j p(M_j) · p(y | I, q, M_j),   (9)

and select masks by joint evidence p(M_j) · p(x | M_j). This is the probabilistic form of the brief's energy
E = Σ λ_k E_k with E = −log p. E_seg is −log p(M), E_depth / E_surface / E_perspective are hypothesis NLLs, and
E_scale is the prior. The λ_k become learned variances instead of hand-tuned weights. Testable claim: geometric
consistency between mask bottom and support plane improves mask choice over the ridge ranker alone. Phase 1 data
showed that depth cues did **not** help the ranker, so this is a genuine risk.

## 7. Rendering (Stage E) and the camera/object relation

**Contact-anchored similarity**: p′ = q + s(p − c_s) (manuscript Eq. 3). Trajectory (manuscript Eq. 4) unchanged.

**Proposition 4 (planar-cutout error).** A point of the object at depth Z_s(1+ε) scales by (1+ε)/(1+sε) relative to
the uniform scale s. The exact error of the first-order form 1 − (s−1)ε is s(s−1)ε²/(1+sε) *(test_prop4)*. The
planar approximation therefore degrades linearly with **(s − 1) × relative object depth**: exactly the large-enlargement
regime. Depth-aware warping via `Motion.project` with per-pixel relative depth removes it at negligible cost.

**Proposition 5 (camera vs object translation).** A camera retreat Δ along the axis with focal ratio k scales a layer at
depth Z by ρ(Z) = kZ/(Z+Δ) about the principal point, and ρ(Z_f) = 1 for Δ = (k−1)Z_f *(test_prop5_camera)*.
Translating one fronto-parallel object from depth Z_s to Z_t scales its image by Z_s/Z_t about its own contact
*(test_prop5_object)*. Both are the ratio of old to new depth (times the focal ratio). Background compression applies
it to every layer about the principal point; relocation applies it to one layer about its contact. With L log-spaced
planes over [Z_min, Z_max] and γ = ln(Z_max/Z_min)/L, snapping both contacts to plane centres changes log s by at most γ,
and this bound is attained *(test_mpi_log_snapping_bound)*. This matches the manuscript's statement (factor e^γ) and
confirms that fine depth is needed for size, but layers are adequate for visibility.

## 8. Computational complexity

| Stage | Cost | Frequency |
|---|---|---|
| Encoder, depth (+σ), calibration, inpainting | network forward passes (≈ 1 s each on 2 CPU cores, Phase 1 Table 12) | once per photo or selection, cached |
| Candidate masks | 3 decoder passes | per click |
| H1 | O(P) patch medians, P ≈ 35 | per drop |
| H2_k | multi-plane RANSAC O(R·N) + IRLS O(I·N), N ≈ 500 strip samples, R ≈ 100, I = 6 | per drop |
| H3, line fusion, (5) | O(1) 3×3 algebra | per drop |
| Reliability (7), fusion (8), gate | O(K·F), K ≤ 6 hypotheses, F ≈ 12 features | per drop |

Per-drop cost is O(R·N) ≈ 5·10⁴ flops-scale operations: well within interactive drag preview on CPU. All networks
stay frozen; only the linear or log-linear reliability models and the gate are trained.

## 9. Pre-registered evaluation (fixed before any model selection)

- **Primary metric:** mean absolute log-scale error |ŷ − y| under the **automatic protocol**, on held-out folds
  (pair-grouped, nested CV for thresholds and regularisation).
- **Secondary:** median APE; hits within 5/10/20%; joint success (hit ∧ mask IoU ≥ 0.5); AURC of the risk–coverage
  curve; coverage at 10% risk; calibration of predicted σ (interval coverage at 50/80/95%).
- **Strata:** growth < 0.9, 0.9–1.1, 1.1–1.5, > 1.5; occluded destinations; truncated sources; indoor/outdoor.
- **Success criterion for C2:** mean |ŷ − y| lower than **both** the depth-only fit (E2) and the constant prior (E6),
  paired 95% CI excluding 0 on the full set. In addition, the > 1.5× stratum improves without the 1.1–1.5 stratum
  worsening by more than 0.02.
- **Power:** with a paired SD of differences ≈ 0.25 in log units, detecting a 0.10 improvement at α = 0.05 and 80%
  power needs n ≈ (2.80 × 0.25 / 0.10)² ≈ 49 moves *per stratum*. ReS has **13** large moves, so ReS alone cannot
  confirm the large-move claim. The new capture (Phase 5) is required, and its target sample size follows from this.

## 10. Testable predictions

| ID | Prediction | Falsified if |
|---|---|---|
| P1 | H3 (and fused H2⊕H3) on ground supports shows less compression than H1: β_H3 closer to 1 | β_H3 CI overlaps β_H1 = 0.42 and excludes 1 |
| P2 | Move-dependent shrinkage (8) beats the global fit on the > 1.5× stratum | no reduction, or CI includes 0 on the new data |
| P3 | Predicted σ is calibrated: 80% intervals cover 75–85% of held-out moves | coverage outside that band |
| P4 | Abstaining on the least reliable 20% lowers the error of the rest by ≥ 20% | AURC not better than random abstention |
| P5 | Depth-aware warping (Prop. 4) lowers silhouette error for large, deep objects | no IoU gain in the > 1.5× stratum |

## 11. Mapping to the brief

| Brief stage | Kept | Changed or dropped (reason) |
|---|---|---|
| A shared geometry | masks, metric depth, σ map, discontinuities, horizon/gravity, support planes | surface normals only as an ablation (planes already give normals: n ∝ Kᵀλ) |
| B hypotheses | H1, H2_k, H3, prior | H3 merged with H2 in line space (Cor. 1); H4 "learned prior" becomes the reliability model plus prior (§5.2); H5 is not a scale hypothesis (Prop. 5) |
| C reliability fusion | softmax gate, inverse variance, mixture, abstention | log-scale fusion via the Gaussian product with compression gains β_i (Prop. 3); averaging across incompatible surfaces forbidden |
| D joint segmentation | yes, as marginalisation (9) | the hand-weighted energy becomes NLL terms |
| E rendering | contact-anchored, occlusion, inpainting | depth-aware warp added (Prop. 4); shadows deferred |
