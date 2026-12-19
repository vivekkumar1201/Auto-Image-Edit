# Phase 2: Literature survey and novelty assessment (V2)

Date: 2026-12-19 · Branch `claude/sweet-newton-g80cpx`

## 0. Method and verification levels

Primary sources were downloaded and read in this session: arXiv, CVF Open Access, Crossref and Wiley abstracts,
reached after the network allowlist was extended for this repository's environment. Every entry carries a
verification level:

| Level | Meaning |
|---|---|
| **R** | Full text retrieved; the method, input specification and evaluation sections quoted here were read |
| **A** | Full text or official page retrieved; abstract and first page checked only |
| **M** | Bibliographic metadata (and abstract where available) verified through Crossref or the publisher |
| **S** | Seen only in search results; **not verified**, must not be cited until checked |

Not reachable: Google Patents refused automated access, and the USPTO host is not allowlisted. The patent lead
below therefore stays at level S.

Search coverage (2024–2026 plus foundations): single-image object repositioning, geometry-aware generative editing,
physically grounded manipulation, monocular metric depth, depth uncertainty, single-view metrology and calibration,
object placement, relative object scale, and selective (abstaining) scale estimation.
This is a focused survey, not a systematic review: no PRISMA protocol was run, so absence of a paper here is not
evidence that it does not exist.

## 1. Per-paper analysis

Conventions: **Translation** = how the destination is specified or estimated. **Scale** = how apparent size at
the destination is determined.

### 1.1 Object relocation and manipulation in a single image

**Iizuka, Endo, Hirose, Kanamori, Mitani, Fukui. Object Repositioning Based on the Perspective in a Single Image.
Computer Graphics Forum 33(8):157–166, 2014. doi:10.1111/cgf.12423 · [M]**
- Problem: interactive repositioning of objects in one photo with consistent size and overlap order.
- Pipeline: layer decomposition (object and background layers). Scene depth is computed from a ground region the user
  marks with a boundary line. Shadow mattes come from user scribbles.
- Translation: user drag. Scale: "object size and order of overlapping are automatically determined during the
  reposition based on the scene depth" (abstract).
- Geometry: ground-plane perspective from a user-specified ground region. Training: none. Evaluation: demonstrations
  (full text not read; no quantitative scale evaluation is known to us).
- Limitations: manual ground specification; a single ground plane.
- **Opportunity:** automatic, size-accurate relocation is a 12-year-old goal. Our contribution cannot be "automatic
  size from depth"; it must be accuracy, reliability and ambiguity handling, measured on real photographs.

**Wang, Cao, Fan, Dong, Li, Xue, Fu. Repositioning the Subject within Image (SEELE, ReS dataset). TMLR, 11/2024.
arXiv:2401.16861 · [R]**
- Problem: subject repositioning; introduces ReS, 100 real image pairs.
- Pipeline: SAM / SAM-HQ selection, then removal and completion by one diffusion model with task inversion, then
  ViTMatte compositing.
- Translation: user-specified destination. Scale: "MiDaS is also used to estimate the perspective relationships among
  subjects and resize the subject accordingly to maintain geometric consistency" (§3). No formula is given.
- Geometry: relative (affine-invariant) MiDaS depth, also used for occlusion order.
- Evaluation: LPIPS and a user study on ReS. **No scale-accuracy metric.** The ReS README states that size and view
  after repositioning are not annotated, so using the target image directly for quantitative analysis may be
  inaccurate.
- **Opportunity:** this is the most direct uncited prior art for the manuscript. It works on the same dataset with
  depth-based resizing. A SEELE-style relative-depth ratio must be a named baseline (it corresponds to the manuscript's
  "relative depth" row in Table 6).

**Pandey, Guerrero, Gadelha, Hold-Geoffroy, Singh, Mitra. Diffusion Handles. CVPR 2024, pp. 7695–7704.
arXiv:2312.02190 · [A]**
- Lifts diffusion activations of a selected object to 3D using proxy depth, applies a **user-specified 3D transform**
  (translation, rotation, scale) and re-projects. Training-free.
- Scale: follows from projecting the transformed 3D proxy; the destination depth is part of the user's transform.
  Limitations: depends on proxy depth quality; the user must specify the 3D edit.

**Sajnani, Vanbaar, Min, Katyal, Sridhar. GeoDiffuser. WACV 2025, pp. 472–482. arXiv:2404.14403 · [A]**
- Treats edits as geometric transforms injected into the attention layers of a pretrained diffusion model;
  zero-shot optimisation. Translation and 3D rotation are given by the user.
- Scale: implied by the user transform and depth. No inference of destination depth.
  Limitations (authors): aliasing, suboptimal disocclusion fill.

**Jiang, Hassanpour, Salameh, Samadi, He, Sun, Niu. PixelMan. AAAI 2025, pp. 4012–4020.
doi:10.1609/aaai.v39i4.32420 · [R]**
- Inversion-free, training-free editing: a pixel copy at the target, then three-branch sampling for harmonisation.
- Translation: user target. Scale: "we interpolate the object pixels based on the resizing scale", i.e. a
  **user-supplied** resize factor. Evaluated on COCOEE and ReS with perceptual and consistency metrics, not scale accuracy.

**Yu, Wang, Kim, Guerrero, Chen, Liu, Lin, Qi. ObjectMover. CVPR 2025, pp. 17682–17691. arXiv:2503.08037 · [R]**
- Fine-tunes a 5B image-to-video transformer as a sequence-to-sequence mover; synthetic game-engine data plus real video.
- Translation: a **target box** M_tar is given as input. Scale: implied by the box; training applies box size
  augmentation (0.8–1.2 synthetic, 1.0–1.5 video). No geometric scale inference.

**Xu, Zhou, Shen, Ma, Yang. PhyEdit. ACM MM 2026, pp. 12641–12650. doi:10.1145/3767308.3835046;
arXiv:2604.07230 · [R]**
- DiT (Qwen-Image-Edit-2511 + LoRA) conditioned on a 3D-projected preview.
- Translation: "Given source image, object mask, and **transition vector Δp_o**", the object is unprojected with
  Depth-Anything-3 depth and pose, translated in 3D (P′ = P + Δp) and re-projected (Eqs. 6–8).
  Scale: follows from the 3D projection; **destination depth is part of the user's 3D vector**.
- Data: RealManip-40K, built from real video clips (paired frames, DA3 depth). Benchmark: ManipEval with DIoU, mask
  IoU, depth AbsRel/δ1.25 and VLM physics scores.
- Limitations: needs a 3D target; paired DA3 depth at training because single-view depth was "not reliable enough".
- **Opportunity:** PhyEdit is the natural renderer to drive with *our* inferred Δp. RealManip-40K is a candidate
  real-data source, but its video pairs can include camera motion, so static-camera filtering is required.

**Oztas, Ceylan, Aksoy, Dundar. RoPEMover. arXiv:2606.27332, 2026 (preprint) · [R]**
- Warps the RoPE of masked tokens in a DiT and injects metric depth (MoGe-2) on the unused temporal RoPE axis.
- Translation and scale: "a **user-specified drag signal (dx, dy, s)** encoding the desired displacement and scale
  change". At inference, target depth uses "a **user provided per-object depth offset Δz**". In training, s comes
  from √(A_tgt/A_src) of ground-truth masks.
- **Opportunity:** this is the strongest rendering-side competitor, and it explicitly delegates s and Δz to the user.
  Our estimator would supply exactly those inputs.

**Liu, He, He, Zhong, Tang, Yang, Gai, Li. SpatialDiff. CVPR 2026 · [R]**
- Instruction-driven movement with an implicit 3D visual-geometry encoder and latent depth supervision (training only);
  20k (image, instruction, target) triplets.
- Scale: implicit and learned. No explicit scale estimate or scale-accuracy metric.

**He, Wang, Wang, Fong, Zhang, Xue, Zheng, Ma. GeoEdit. arXiv:2606.30003, 2026 · [A]**
- Training-free Lift–Manipulate–Render–Denoise pipeline; input includes a "user-specified 3D transformation T".
  GeoEditBench evaluates pose accuracy. Scale is user-given.

**Li, Wu, Gong. PhyScale. arXiv:2611.38935, 2026 (preprint) · [R]**
- Problem: correct implausible *physical* sizes in generated images.
- Pipeline: a knowledge base of typical object dimensions, then a pose-aware cuboid "observer", a geometric planner,
  and a RoPE-controlled editor (following RoPEMover), adapted with LoRA on 2,468 Kubric renders.
- Translation and scale are **inferred, not user-given** ("requires no user-provided layouts, boxes, or resize factors").
  The contact point is "the horizontal center of the mask's bounding box at its lowest occupied row". The camera ray
  through the contact intersects a ground plane whose horizon is fitted from MoGe-2 depth on ground pixels, with
  *fixed* intrinsics and camera height. Ground depth uses d ≈ f·h_c/(y_c − y_h). Apparent scale a = exp(c_s − c_d).
- Evaluation: GenScale (relative-size plausibility) and controlled renders. Not apparent-scale error against real
  destination photos.
- Limitations (authors): ground-supported objects; post-generation correction; fixed camera priors.
- **Implication:** the horizon rule (the brief's H3) and the bounding-box contact rule are already used by PhyScale,
  so they are *components to cite*, not contributions. PhyScale's goal (plausible physical size) differs from ours
  (the size implied by a user-chosen destination with fixed physical size), and it has no uncertainty, multi-surface
  ambiguity handling or real-photo scale benchmark.

**Li, Whitton, Wu, Gong. GenScale: A Benchmark for Relative Object Scale in Image Generation and Editing (with ReScale).
NeurIPS 2026 Datasets & Benchmarks. arXiv:2609.00525 · [A]**
- 900 entries and 1,643 pairwise scale relations; an ordinal human-calibrated judge; ReScale, a VLM post-processing
  agent. This is relative-scale plausibility, not relocation.

### 1.2 Object placement (where and how large to paste)

**Zhu et al. TopNet. CVPR 2023. arXiv:2304.03372 · [A]**: a dense 3D heatmap over location × scale. Its scale is
evaluated by fixing the ground-truth location and computing box IoU. Learned plausibility, not geometry.

**Zhou, Zuo, Ma, Cheng. BOOTPLACE. CVPR 2025, pp. 19294–19303. doi:10.1109/CVPR52734.2025.01797 · [A]**: placement
as detection on object-subtracted images. The authors note that perspective modelling is absent.

*Opportunity:* placement methods learn plausible boxes from data. None conditions on a user-chosen destination with
fixed physical object size, which is our setting.

### 1.3 Single-view geometry, calibration and metrology

**Criminisi, Reid, Zisserman. Single View Metrology. IJCV 40(2):123–148, 2000 · [M]**: affine measurements from a
reference plane and its vanishing line. Length transfer between points on the same plane. Assumes the plane is known.

**Hoiem, Efros, Hebert. Putting Objects in Perspective. IJCV 80(1):3–15, 2008 (CVPR 2006) · [M]**: joint inference
of horizon, camera height and object scale. Object image height ∝ (v_b − v_h) under a ground-plane, level-camera model.
This is the foundation of the H3 rule s₃ = (v_t − v_h)/(v_s − v_h).

**Zhu et al. Single View Metrology in the Wild. ECCV 2020. arXiv:2007.09529 · [A]**: learned priors recover camera
height, horizon, FoV and absolute object heights. Applied to virtual object insertion.

**Veicht, Sarlin, Lindenberger, Pollefeys. GeoCalib. ECCV 2024. arXiv:2409.06704 · [A]**: single-image intrinsics and
gravity estimated by an optimiser on a learned perspective field, **with uncertainty estimates**. Directly usable for
horizon estimation with σ.

### 1.4 Monocular metric depth and uncertainty

**Yang et al. Depth Anything V2. NeurIPS 2024. arXiv:2406.09414 · [A]**: synthetic-label teacher with pseudo-labelled
student. The metric checkpoints are fine-tuned on Hypersim (indoor, 20 m cap) and Virtual KITTI 2 (outdoor, 80 m cap).
This is the repository's depth model.

**Bochkovskii et al. Depth Pro. ICLR 2025. arXiv:2410.02073 · [A]**: zero-shot metric depth plus focal length;
sharp boundaries.

**Piccinelli et al. UniDepthV2. arXiv:2502.20110 · [A]**: metric 3D points from one image with "an additional,
uncertainty-level output". A per-pixel σ is available off the shelf.

**Wang et al. MoGe-2. arXiv:2507.02546 · [A]**: metric point maps; used by both RoPEMover and PhyScale.

**Jiang, Luo, Song, Li, Lou, Xu. What the Averages Hide: Monocular Metric Depth Models Still Fail in Everyday Scenes, Mostly on Scale.
arXiv:2611.20518 · [A]**: across 12 models on 7 benchmarks, the best model is badly wrong on 7.7% of images, and in
79.3% of failures the *structure is right and only global scale is wrong*.
**Relevance:** a global scale error cancels in a depth ratio Z_s/Z_t, so ratio-based scaling is robust to the dominant
failure mode. The remaining error is spatially varying, which matches the manuscript's Table 9 (smooth errors hurt most).

**Landgraf, Qin, Ulrich. A Critical Synthesis of Uncertainty Quantification and Foundation Models in Monocular Depth
Estimation. arXiv:2501.08188 · [A]**: five UQ methods fused with DAv2. Gaussian-NLL fine-tuning gives reliable
uncertainty at baseline cost. This gives a route to a σ map for H1 and H2.

### 1.5 Layered representations and camera-side reprojection

**Zhou et al. Stereo Magnification. ACM TOG 37(4), 2018 · [M]**. **Tucker & Snavely. Single-View View Synthesis with
MPIs. CVPR 2020, pp. 548–557 · [M]**. **Shih et al. 3D Photography using Context-Aware Layered Depth Inpainting.
CVPR 2020, pp. 8025–8035 · [M]**. All model camera motion, where every layer moves together.

**Banerjee, Paik, Sen. Wide2Long. ICCV 2025, pp. 29001–29009. doi:10.1109/ICCV51701.2025.02693 · [M]**: depth layering,
layer-wise inpainting, redundancy reduction and layer scaling with CNN-estimated parameters for lens-compression
simulation. Full text not read (CVF PDF not retrieved).
*Note: arXiv 2504.00401, which a search engine attributed to Wide2Long, is a different paper (video portrait correction).*

### 1.6 Selective (abstaining) scale estimation

**Yang, Choi. METRIC-GS: Selective Metric-Scale Estimation for 3D Gaussian Splatting. arXiv:2611.06020 · [A]**: fuses
instance-level size priors by robust ML and abstains through an inlier-mass test, which doubles as a router to a heavy
metric model. Multi-view 3DGS, not single-image relocation, but it is the closest precedent for our Stage C
(reliability-aware fusion with abstention). It must be cited, and our fusion must be distinguished from it.

### 1.7 Leads not verified (level S, do not cite yet)

- US 9,542,722, "Automatic scaling of objects based on depth map for image editing": a search snippet describes
  s = (depth at original position)/(depth at moved position) with a bottom touch point. The claims were not read
  (Google Patents blocked automated access). If confirmed, the contact-depth ratio rule itself is patented prior art.
- SpatialEdit (arXiv 2604.04911): abstract read [A]; a synthetic 500k Blender spatial-editing benchmark. Its scale
  metric has not been checked.

## 2. Novelty comparison matrix

| Method | Destination input | Scale inferred (not user-given)? | Depth/geometry used | Support-surface reasoning | Uncertainty or abstention | Multi-surface ambiguity | Scale accuracy vs real photos | Training-free geometry |
|---|---|---|---|---|---|---|---|---|
| Iizuka 2014 | 2D drag | ✅ | user-marked ground plane | single plane (manual) | ✗ | ✗ | ✗ | ✅ |
| SEELE / ReS 2024 | 2D location | ✅ (unspecified) | MiDaS relative | ✗ | ✗ | ✗ | ✗ (LPIPS only) | ✅ |
| Diffusion Handles 2024 | 3D transform | ✗ | proxy depth | ✗ | ✗ | ✗ | ✗ | ✅ |
| GeoDiffuser 2025 | 2D/3D transform | ✗ | depth | ✗ | ✗ | ✗ | ✗ | ✅ |
| PixelMan 2025 | 2D + resize factor | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✅ |
| ObjectMover 2025 | target box | ✗ (box) | learned | ✗ | ✗ | ✗ | ✗ | ✗ |
| PhyEdit 2026 | 3D vector Δp | ✗ | DA3 depth and pose | ✗ | ✗ | ✗ | ✗ (DIoU / mask IoU / depth) | ✗ |
| RoPEMover 2026 | (dx, dy, s) + Δz | ✗ | MoGe-2 | ✗ | ✗ | ✗ | ✗ | ✗ |
| SpatialDiff 2026 | text | implicit | latent 3D features | ✗ | ✗ | ✗ | ✗ | ✗ |
| GeoEdit 2026 | 3D transform | ✗ | lifted proxy | ✗ | ✗ | ✗ | ✗ | ✅ |
| PhyScale 2026 | none (planned) | ✅ | MoGe-2 horizon, fixed camera | single ground plane | abstains if fit fails | ✗ | ✗ (renders, GenScale) | ✅ |
| METRIC-GS 2026 | n/a (3DGS scale) | n/a | multi-view | ✗ | ✅ robust ML + abstention | ✗ | n/a | ✅ |
| **Repository (current)** | 2D drop | ✅ | DAv2 metric, paired inverse-depth strips | ✅ paired strips, surface prompt | heuristic gate | partial (asks the user) | ✅ ReS widths, 162 moves | ✅ |
| **Proposed V2** | 2D drop | ✅ | multi-hypothesis | ✅ competing planes | ✅ calibrated σ, risk–coverage | ✅ retained hypotheses | ✅ ReS plus new capture | ✅ + light learned gate |

## 3. Which proposed V2 components are *not* novel

| Brief component | Prior art | Status |
|---|---|---|
| H1 depth ratio s = Z_s/Z_t | Iizuka 2014 (ground depth); SEELE 2024 (MiDaS); patent lead (S) | Baseline, cite |
| Contact-anchored scaling at bbox bottom centre | PhyScale 2026; patent lead (S) | Cite |
| H3 horizon rule s = (v_t − v_h)/(v_s − v_h) | Hoiem 2008; Criminisi 2000; PhyScale 2026 | Baseline, cite |
| H2 plane continuation | Criminisi 2000 (same-plane transfer); repository's own earlier work | Incremental |
| H5 layer reprojection equivalence (log-spaced MPI ⇔ exponential rule) | Follows from the pinhole relation; Wide2Long and ref. [6] are the camera-side counterparts | A modest analytic note, not a headline contribution |
| Rendering with a DiT given scale | RoPEMover, PhyEdit, ObjectMover | Out of scope; use as renderers |

## 4. Research gap (verified)

1. **Every recent geometry-aware editor delegates destination depth or scale to the user** (Δp in PhyEdit; s and Δz
   in RoPEMover; a target box in ObjectMover; a 3D transform in Diffusion Handles, GeoDiffuser and GeoEdit; a resize
   factor in PixelMan). Methods that do infer size (Iizuka, SEELE, PhyScale) rely on one cue (one ground plane or
   relative depth) with no reliability estimate.
2. **No surveyed work measures apparent-scale error of automatic relocation against real destination photographs.**
   ReS/SEELE evaluate perceptual quality only. PhyScale evaluates on renders and plausibility judges. PhyEdit measures
   DIoU, mask IoU and depth against video frames with a *given* 3D target.
3. **No surveyed relocation method represents support-surface ambiguity**, where one destination pixel admits several
   physically incompatible depths (floor vs table top vs occluder). Systems either pick one surface or ask the user.
4. **Metric-depth failures are mostly global-scale errors** (arXiv 2611.20518). These cancel in ratios, so the
   residual risk is spatially varying error. That is exactly what a per-move reliability model should detect; no
   relocation method models it.
5. **Our Phase 1 evidence:** depth-based estimators under-enlarge large moves systematically (slope 0.43; 100% of
   > 1.5× moves under-sized by fitted rules), and a constant prior is competitive on moderate moves. A global
   calibration cannot resolve this trade-off.

## 5. Defensible contribution statements (provisional, to be confirmed by Phase 5)

C1. **Problem formulation:** apparent-scale inference for user-directed single-image relocation from a 2D drop alone,
    explicitly separated from physical 3D translation, with a stated identifiability analysis: which drops determine
    scale, and which are ambiguous between support hypotheses.
C2. **Reliability-aware multi-hypothesis estimator:** competing geometric hypotheses (direct depth, competing support
    planes, horizon), each with a calibrated σ. A light learned gate fuses them in log-scale, keeps incompatible
    hypotheses separate instead of averaging them, and abstains with a measurable risk–coverage trade-off.
    *Must be shown to beat the depth-only fit and the constant prior per growth stratum.* METRIC-GS and PhyScale must
    be cited as the closest fusion/abstention and geometric precedents.
C3. **Benchmark:** the first real-photograph apparent-scale benchmark for relocation (ReS 162 moves, a static-camera
    subset of RealManip-40K if licensing and filtering allow, and a new measured capture), reporting stratified CIs
    and joint segmentation-and-scale success.
C4. **Analysis:** attenuation of calibrated depth-ratio scaling under depth noise, and its consequence for large
    enlargements. Measured, with a correction that is tested rather than assumed.

Claims to avoid: "first automatic resizing on relocation" (Iizuka, SEELE, PhyScale), "first horizon or ground-plane
scaling" (Hoiem, PhyScale), "first depth-aware relocation" (RoPEMover, PhyEdit, Diffusion Handles).

## 6. Corrections to the current manuscript's references (`auto_background_edit.pdf`)

| Ref. | Issue | Correction |
|---|---|---|
| [12] ReS | Author list incomplete; venue missing | Y. Wang, C. Cao, **K. Fan**, Q. Dong, Y. Li, **X. Xue**, Y. Fu. *TMLR*, 2024. arXiv:2401.16861 |
| [14] PhyEdit | Cited as arXiv only | *Proc. ACM MM 2026*, pp. 12641–12650, doi:10.1145/3767308.3835046 |
| [1] Criminisi | Correct (IJCV 40(2):123–148, 2000) | — |
| [5] Wide2Long | Correct; add DOI | doi:10.1109/ICCV51701.2025.02693 |
| [11] PixelMan | Correct; add pages | AAAI-25, pp. 4012–4020 |
| [10] GeoDiffuser | Correct; add pages | WACV 2025, pp. 472–482 |
| [9] Diffusion Handles | Correct; add pages | CVPR 2024, pp. 7695–7704 |
| [13] BOOTPLACE | Correct | — |
| Missing | SEELE uses depth-based resizing on ReS | Cite and compare (§1.1) |
| Missing | Iizuka et al. 2014; Hoiem et al. 2008 | Cite as foundational prior art for automatic size and horizon scaling |
| Missing | RoPEMover, PhyScale, ObjectMover, SpatialDiff, METRIC-GS, "What the Averages Hide" | Cite in related work |

## 7. Consequences for Phase 3 design

- **Baselines to add:** SEELE-style relative-depth ratio; PhyScale-style horizon rule with GeoCalib or MoGe-2 horizon
  (H3); the constant growth prior; the depth-only fit.
- **Uncertainty sources available off the shelf:** UniDepthV2 per-pixel uncertainty; GeoCalib horizon uncertainty;
  DAv2 with GNLL fine-tuning (Landgraf et al.) if training is feasible; plane-fit residuals (already computed).
- **Data:** ReS (n = 13 large moves, too few on its own); RealManip-40K (real pairs with depth, but video-derived:
  filter static-camera clips; access requires a request); controlled synthetic renders (Kubric/Blender), reported
  separately; a new capture with measured positions.
- **Rendering:** treat RoPEMover or PhyEdit as optional downstream renderers that take our inferred (s, Δz) or Δp.
  The contribution stays in the estimator.
