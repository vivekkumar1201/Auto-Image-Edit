# Inferring Object Translation from a Single Drop Point

**Research note · Geometry, interaction and evaluation**

## 1 The missing coordinate

A user drags a basketball from the far end of a court to a point near the bottom of a photograph. A click selects the ball. Its estimated base gives the source contact $p$. The gesture ends at $q$, the intended new contact. The drop specifies a camera ray. The missing quantity is the distance along that ray. A bench and the floor behind it can project to the same pixel.

**Research question.** When do a single photograph, a selection and a destination identify the signed change in camera depth? When do we need to know whether the user intends to approach the camera or remain on a particular surface?

![Implemented translation unit. RGB, mask, depth, placement and final output come from the bundled Torchvision dog photograph. The sample strips are schematic. The numerical readout is an example prediction with explicit approach intent.](translation.png){width=100%}

**Main result.** With supplied masks on 58 photographic moves requiring more than 10% enlargement, the direction-conditioned model gives 17.08% mean width error. The earlier unconstrained model gives 22.52%, while a constant growth factor fitted to training pairs gives 15.43%. With simulated point masks, conditioning increases mean error. A geometric plane estimator excels on simulated continuous support but loses this advantage when the intended surface changes.

**Scope.** The editor requires one RGB image. We hold segmentation, monocular depth prediction, removal and compositing fixed. We evaluate the translation unit separately on photographs and analytic scenes. Only the latter provide physical ground truth. No other generative editors were rerun.

\newpage

## 2 From background reprojection to object motion

The supplied *Alpha Guided Depth Aware Framework for Background Compression with Modified CoAtNet and Improved Walrus Optimization Algorithm* refines depth near alpha boundaries, forms depth planes and changes their scale around the image center (§§3.4–3.6). Eq. 23 assigns $\rho=\exp[\gamma(n_f-n)]$ to each layer relative to a reference plane. Table 7 reports that disabling scaling improves SSIM from .5501 to .5756 and reduces LPIPS from .5641 to .4628. Those results concern lens compression. They argue for checking the scaling assumption independently.

Here the camera stays fixed. We transfer two ideas, separating the object from support geometry and retaining depth order during compositing. We exclude selected pixels from surface fits and estimate continuous inverse depth. The selected object receives one proposed 3D translation. The bounding-box base replaces the image center as the anchor. Independent per-layer scaling, CoAtNet matting and the earlier optimizer are outside the implementation.

### Where existing methods obtain the motion

| Prior work | Input or method | Relevance |
|:----------------|:-----------------------------|:---------------------------------|
| Criminisi et al. [1] | Reference planes and vanishing geometry | Perspective measurement on a plane is established. |
| GeoDiffuser [2] | A specified transform guides attention and feature transfer | Transformation adherence can be studied separately from inferring the transform. |
| PixelMan [3] | Copies pixels and interpolates them at a requested resize factor | We reuse its ReS cases with a different endpoint protocol. |
| BOOTPLACE [4] | Detects candidate placement regions and associates objects with regions | Our contact pixel is fixed. The unknown is its depth. |
| PhyEdit [5] | Eqs. 6–8 unproject, apply a transition vector and render a preview | Its released batch code uses a supplied destination depth. Our solver estimates that quantity. |
| RoPEMover [6] | Depth-aware rotary positional embeddings. Its API accepts displacement, depth offset and scale, or infers extent from a target mask | Such a renderer could consume an estimated control. Integration remains untested. |

**Boundary of the contribution.** The narrower hypothesis is that agreement between two strips of visible support can indicate when to transport a contact to the intended destination ray. We test that hypothesis separately from the effect of supplying a direction. The literature already covers depth-aware relocation, planar geometry and generative completion. This targeted reading cannot establish first publication.

\newpage

## 3 Deriving the translation

For a fixed pinhole camera, write $r=Z_t/Z_s$ for the ratio of positive axial depths. With homogeneous endpoints $\tilde p,\tilde q$ and camera intrinsics $K$, the displacement is

$$\Delta X=Z_s K^{-1}(r\tilde q-\tilde p),\qquad \Delta Z/Z_s=r-1. \qquad (1)$$

The second expression needs no focal length. The first requires intrinsics at the working resolution and a source-depth estimate. A common multiplicative bias cancels in $r$ but rescales the vector. The API omits the camera vector when $K$ is absent.

A point at pixel $u$ with relative depth $\rho=Z(u)/Z_s$ moves under the same translation. After a fraction $t$ of that displacement its image coordinates are

$$u_t=\frac{\rho u+t(rq-p)}{\rho+t(r-1)}. \qquad (2)$$

The denominator must remain positive. For a flat cutout at $\rho=1$ this becomes a similarity anchored at the contact. Projected base and scale are

$$p_t=\frac{(1-t)p+trq}{1-t+tr},\qquad s_t=\frac{1}{1-t+tr}. \qquad (3)$$

The final base lands at $q$ and width changes by $1/r$. In Figure 1 the base moves from $(310,385)$ to $(156,443)$ with estimated $r=.7334$. At half travel the base reaches $(244.84,409.54)$ at 1.154× size. At arrival it is 1.364×. Linear pixel interpolation would put the midpoint at $(233,414)$. Constant 3D velocity is an interpolation assumption. We have no recorded trajectory. The solver supports Eq. 2 for individual points. The RGB renderer uses Eq. 3 and cannot reconstruct newly exposed object faces.

### Support evidence along the drag

A plane $n^TX=d$ implies $1/Z=n^TK^{-1}\tilde u/d$, affine in image coordinates. At 17 stations along the contact segment we sample two grids below and horizontally to either side of each station. Each has six columns and five rows. With $R=\max(4,\mathrm{round}(.045\min(H,W)))$, horizontal magnitudes span $.45R$ to $1.55R$, and vertical offsets span $.15R$ to $1.35R$ downward. We exclude selected pixels, invalid depths and out-of-frame samples.

Each strip fits inverse depth independently. Six weighted least-squares iterations penalize residuals $e_i=Z_i(a u_i+b v_i+c)-1$ with weights $1/[1+(e_i/.04)^2]$. Require a full-rank fit, 40 valid samples and 12 per third of the path. Each third must have 70% of samples within 8% residual. Both endpoint depths must be positive and agree between strips within a factor of 1.12. These thresholds are heuristic. The two strips can share a systematic error.

\newpage

## 4 How the unit chooses a destination

**Local prediction.** Median depths come from seven columns and five rows beginning at each base. The earlier log-scale model uses $\mu=a\log(d_s/d_t)+b(v_t-v_s)/H$. The deployment fit gives $a=.5722$, $b=.5430$. Effective target depth is $d_s\exp(-\mu)$. We keep the observed local depth $d_t$ as the visibility reference. Changing the width predictor should not automatically move an occluder.

**Surface check.** Combine accepted strip depths by their geometric mean at each endpoint. Require source agreement with the local patch within a factor of 1.12. Override local calibration only if the inferred destination is more than 1.25 times as deep as the observed patch. This hypothesizes a nearer obstruction. The fitted depth then controls both motion and visibility. A plausible surface still need not be the intended one.

**Same surface.** If the user specifies continuation on the original support, remove the destination-depth test. When the inner fits fail or disagree with the source, retry both grids an extra $1.5R$ horizontally outward. If neither passes, use the local depth ratio and report the fallback. We added this retry after examining the initial simulations. Wider sampling can reach unrelated objects.

**Toward camera.** Under a rigid front-facing model a forward move has $L=\log s>0$. Clamping a negative estimate to zero leaves the size unchanged. Instead, assume a normal error model for $L$ centered on the surface-check prediction $\mu$, with spread

$$\sigma=c\sqrt{\lVert q-p\rVert/\sqrt{W^2+H^2}}. \qquad (4)$$

For the standard normal CDF $\Phi$, the median conditional on approach is

$$\hat L=\mu+\sigma\Phi^{-1}\left(1-\tfrac12\Phi(\mu/\sigma)\right). \qquad (5)$$

This follows by setting the upper-tail probability to half the mass above zero. A zero-length drag returns the original size. The spread law is a heuristic that makes the correction vanish as the endpoints coincide. Estimate $c$ from the median of absolute local-model residuals divided individually by the square root of normalized drag length, then divide that median by .67449. Each fold uses its training pairs only. The deployment estimate is .5157. The model is an empirical conditional estimator.

**Outputs.** The editor exports fractional axial change, five time samples and both depth interpretations. Supplying intrinsics enables the camera-space vector. The visibility test suppresses pixels with scene depth less than 95% of the chosen visibility depth outside the source selection. Big-LaMa supplies the clean plate. The optional modes leave the previous editor default intact.

\newpage

## 5 Photographic benchmark

ReS [7] provides 162 directed edits on 100 photographic pairs. Reverse directions stay in the same fold of five. We reuse the 384-pixel long-edge outdoor Depth Anything V2 predictions, masks and training splits. The target bottom center comes from a reference mask, using a full-object annotation where available in 38 directions. This endpoint carries information about the destination silhouette. It is a simulated gesture. We score the renderer's opacity and geometry without repeating RGB inpainting.

**Table 1. All 162 moves with supplied masks.** Width error is mean $100|s w_s/w_t-1|$ before clipping. IoU compares rendered opacity above .5 with the visible target. Centroid error measures Euclidean separation of their centers of mass in working pixels. Anchor error alone would be zero by construction.

| Rule | Width error | IoU | Centroid error |
|:---------------------------|----------:|--------:|------------:|
| Fixed size | 41.13% | .432 | 20.93 |
| Cursor with fixed fallback | 30.16% | .501 | 16.76 |
| Earlier calibration | 30.46% | .507 | 16.72 |
| Raw endpoint medians | 31.79% | .495 | 17.45 |
| Inner strips or local ratio | 32.24% | .493 | 17.60 |
| Same surface with outer retry | 32.12% | .494 | 17.55 |
| Selective surface check | 30.70% | .507 | 16.74 |

The inner fits agree on 82 moves. Selective checking overrides calibration on two. We find no overall improvement. Testing same-surface mode across all moves is a sensitivity check because ReS has no true support identities.

**Table 2. Mean width error on 58 moves with more than 10% growth.** The point is simulated at the most interior source-mask location. Boxes expand source bounds by 10% on each side. The direction instruction is simulated from observed growth. The earlier model receives no such cue.

| Rule | Supplied mask | MobileSAM point | MobileSAM box |
|:---------------------|----------:|--------:|--------:|
| Earlier calibration | 22.52% | 53.31% | 25.06% |
| Cursor, no shrinkage | 19.92% | 57.03% | 23.05% |
| Training median growth | 15.43% | 60.52% | 21.29% |
| Toward camera | 17.08% | 57.96% | 23.06% |

Conditioning changes annotated error by −5.43 points versus calibration (95% pair bootstrap interval −7.99 to −3.11) and +1.66 versus the training median (−2.04 to +5.98). Without the plane override the error is 16.99%. The direction cue explains most of the gain. With point selections the change versus calibration is +4.65 (−3.54 to +15.35). Forcing approach on 74 shrinking cases raises error from 43.73% to 92.18%. Intervals use 10,000 pair resamples with fixed predictions. The constant uses the training median among all growing cases.

\newpage

## 6 Known-motion experiments

We generated two sets of 200 camera configurations with five conditions each. A 320 × 240 pinhole camera with focal length 240–380 pixels observes a plane $Y+\alpha X+\beta Z=h$. We sample $h$ from 1.2–1.8 m, $\alpha$ from −.075 to .075 and $\beta$ from .12 to .22. Ray intersections give the true contacts. A circular source mask marks a flat object. All movements approach the camera. These are analytic depth arrays, without RGB inference or physical capture.

**Table 3. Mean displacement error in meters on the second seed.** We compute $\lVert\widehat{\Delta X}-\Delta X\rVert_2$. Depth is multiplied by $\exp(\epsilon)$ with zero-mean Gaussian noise of standard deviation .015 in log units. The first set used blocker half-widths of 3–15 pixels. The second spans 3–25 pixels. Each row contains 200 cases. The noiseless control is omitted from the table. Both single-pixel and same-surface estimates recover that ideal plane to numerical precision.

| Condition | Single pixels | Calibration | Surface check | Same surface |
|:--------------------------|--------:|--------:|--------:|--------:|
| Continuous plane, noise | .128 | 1.150 | 1.150 | .017 |
| Hidden floor intended | 1.560 | .461 | .397 | .830 |
| Near blocker intended | .117 | 1.532 | 1.517 | .762 |
| Depth step | .123 | 1.428 | 1.428 | .340 |

On noisy continuous planes, same-surface midpoint error is .037 pixels versus .385 with single pixels. On the hidden floor it is 6.45 pixels versus 2.15 for the selective check. The outer retry recovers 41 additional fits after 27 inner fits, while 132 cases use local fallback. The narrower first set gave .586 m mean same-surface error on hidden floors. A fresh seed tests a wider range within the same generator. Neither set measures performance on phone photographs.

### Why depth alone cannot decide

Hidden-floor and near-blocker cases have identical observations and endpoints but different intended depths. A deterministic estimator receiving only those observations returns the same answer. For two admissible translations $T_1,T_2$, the triangle inequality gives

$$\max_i\lVert\hat T-T_i\rVert_2\ \geq\ \tfrac12\lVert T_1-T_2\rVert_2. \qquad (6)$$

These paired counterexamples motivate evaluating the value of one extra interaction. A low plane residual alone cannot resolve intention. The best method also changes with the test. Averaging all conditions would obscure the difference.

**Interpretation.** The geometric solver is defensible as an option for continuous support. The direction model requires a deliberate user choice. The experiments do not justify replacing the existing automatic default. A physical accuracy claim requires independently measured contacts.

\newpage

## 7 A falsifiable thesis claim

**Candidate contribution.** Estimate the set of plausible translations on a destination ray from two-sided support evidence and quantify how much ambiguity one interaction removes. A solver can recover a floor precisely yet make a large placement error if the user wants a bench. The scientific question is whether the system can identify when this ambiguity matters. The current implementation provides competing estimates and testable failure cases. It does not establish a reliable decision policy.

### A decisive next experiment

1. **Measure motion independently.** Lock the camera, calibrate intrinsics and register a floor and platform using surveyed markers. Measure starting and ending base positions. Use the calibrated rig for labels only. Include a basketball, box and irregular rigid object. Capture an empty background and destination photo.
2. **Separate geometry from intention.** Put two reachable supports on the same ray. Collect identical drops with different support instructions. Include lateral motion, recession, changing camera pitch, blocked ground and steps. Record gestures independently of destination silhouettes.
3. **Freeze before testing.** Split by room, object instance and camera setup. Use development scenes to choose thresholds. Estimate sample size from a separate pilot's paired variability. Fix a minimum meaningful reduction in centimeters and a correction budget.
4. **Match information.** Compare pixel depth, a single local plane, paired strips, the outer retry and calibration with identical inputs. Compare direction conditioning against the median and no-shrinkage baselines with the same cue. Compare one support tap against a randomly allocated tap budget.
5. **Report failures.** Primary outcomes should include vector error and signed axial bias. Report wrong-surface rate, large-error frequency, coverage, interaction time and midpoint error. Analyze uncertainty across rooms. Test supplied masks before automatic selection. Reject the claim if the advantage disappears on held-out rooms.

### Sources and reproducibility

[1] A. Criminisi, I. Reid and A. Zisserman. *Single View Metrology*. IJCV 40, 2000.

[2] R. Sajnani et al. [GeoDiffuser](https://arxiv.org/abs/2404.14403v2), §4. WACV 2025. Supplied manuscript.

[3] L. Jiang et al. [PixelMan](https://arxiv.org/abs/2412.14283v2), resizing and ReS evaluation. AAAI 2025. Supplied manuscript.

[4] H. Zhou et al. [BOOTPLACE](https://github.com/RyanHangZhou/BOOTPLACE). CVPR 2025. Author implementation.

[5] R. Xu et al. [PhyEdit](https://arxiv.org/abs/2604.07230v3), §3.2, and [geometry code, lines 155–195](https://github.com/nenhang/PhyEdit/blob/416190a04874637cbc32f2d6f30f9db039764f9f/phyedit/utils/geometry_utils.py#L155-L195). Supplied manuscript and release.

[6] İ. Öztaş et al. [RoPEMover](https://github.com/ipekoztas/RoPEMover/tree/7bf27db12f6b718990dadcba48f57676c9fb03a8), arXiv 2606.27332, 2026. Author description and inference interface.

[7] Y. Wang et al. [ReS](https://github.com/Yikai-Wang/SEELE-ReS), 2024, via [PixelMan release](https://github.com/LiyaoJiang1998/PixelMan/tree/a901a2e64c0de2b4b23e92323d19e6bca278e730/datasets/ReS).

[Code and per-move results](https://github.com/vivekkumar1201/Auto-Image-Edit/tree/80299c72a7e843c47c8ed63d369c388501e8deb8/experiments/translation) · [Torchvision example](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/gallery/assets/dog1.jpg)
