---
title: "Which Surface Did the User Mean?"
subtitle: "Support ambiguity in perspective-consistent object relocation from a single photograph"
fontsize: 11pt
geometry: margin=0.92in
colorlinks: true
---

## Abstract

Moving an object across a photograph requires an editor to infer its new apparent size. If a basketball is dropped onto a pixel occupied by a player's shoe, the intended destination may be the court behind the shoe. Even exact depth at the visible pixel then gives the wrong scale. We study this ambiguity under a fixed-camera editing contract in which a user supplies an object selection and a two-dimensional destination. We relate the problem to eleven editing and placement methods reported in 2024–2026 and evaluate a training-free reference implementation. Across twenty synthetic translations, known support geometry gives 0.73% mean rendered-diameter error. In a separate constructed example, two intentions compatible with identical observed depths require scale factors of 1.5 and 3.0. Any single prediction incurs at least 33.3% relative error on one intention. A contextual disagreement test flags the ambiguous pair but still accepts an incorrect placement behind a wide occluder. We propose an architecture that retains alternative support hypotheses, propagates their uncertainty to projected size and requests a reference tap when the ambiguity matters. We specify a paired photographic and user evaluation for testing its value. The present results establish a failure mechanism and a reproducible baseline.

**Keywords** — image-based object manipulation, monocular depth, support surfaces, selective prediction, interactive computational photography

## 1. Introduction

A rigid ball resting on a court offers a practical test of perspective in interactive editing. Moving it towards the camera should enlarge its projected diameter. Moving it laterally at constant depth should preserve its size. Under a pinhole camera, both operations are elementary once the two depths are known. The challenge arises earlier. A two-dimensional drag endpoint determines a viewing ray, and a support constraint determines where an object can sit on that ray. More than one support can be plausible. The cost of a wrong choice is particularly visible for an object with familiar size or identifiable markings.

This question follows from an earlier background-reprojection manuscript [1]. Figure 1 of that work processes a foreground matte and a refined depth map into a multiplane image, transforms layers, fills missing content and composites the result. Its desired output represents a change of camera configuration. Our desired output represents a change of object position with the camera fixed. A correct evaluation therefore needs a photograph of the same object at the intended destination. A reference taken with a longer lens measures a different transformation.

Our contributions are a task definition that exposes ambiguity between visible depth and intended support, a reproducible analysis using the sampler of a working image editor, and a proposed decision rule linking depth ambiguity to an editing action. We ask three questions. **RQ1:** When can reliable local depth still yield an incorrect scale? **RQ2:** Which ambiguities can context detect, and which require user information? **RQ3:** At comparable levels of automatic completion, can an intent-aware editor lower scale error and reduce corrective gestures? We give analytical and constructed experimental answers to the first two and an evaluation protocol for the third.

## 2. Literature review and research position

We examined author-maintained project materials, method summaries and benchmark guides for eleven relevant conference works, using their reported publication or acceptance year. The companion evidence review records the search terms, selection scope, sources and task-specific comparison for every work. This targeted survey favors publicly documented implementations. Publisher-index access was restricted, so bibliographic status for recent work is attributed to the cited authors where indicated.

### 2.1 From dragging to geometric control, 2024

DiffUHaul addresses same-image relocation through attention masking and feature sharing within a localized diffusion model [2]. It explicitly treats appearance preservation during dragging. A destination layout, however, can supply some of the answer to a scale-estimation task. Diffusion Handles lifts diffusion activations using depth, applies a 3D transform, and uses the transformed features and depth for synthesis [3]. Image Sculpting reconstructs a 3D object, edits it geometrically and refines its re-rendered appearance [4]. Both provide a way to render a specified translation. ObjectDrop studies another part of the problem. Counterfactual photographs of scenes before and after removal supply evidence about shadows, reflections and other effects that a pasted mask misses [5]. Together these papers motivate evaluating three decisions separately: selecting the intended transform, applying it, and repairing the scene.

### 2.2 From plausible placements to user-specific ones, 2025

GeoDiffuser injects geometric transformations into diffusion attention and addresses style, illumination and disocclusion [6]. FlowDrag derives a dense deformation field from mesh edits [7]. Both make a coherent case for geometry-guided synthesis. BOOTPLACE learns candidate placement regions from object-subtracted scenes using detection transformers and object–region association [8]. Such regions could be priors over plausible supports. PlaceIt3D explicitly evaluates semantically and geometrically valid placement from a point cloud, an asset and a language instruction [9]. Its extra inputs help resolve relationships such as “on the table.” Our setup asks how far one can get when only the drop pixel conveys this intention.

### 2.3 The closest competing architecture, 2026

PhyEdit is a direct precedent for an integrated editor. Its released interface uses Depth Anything 3, SAM 3 and a reconstructed point cloud for 3D translation and rotation, followed by a Qwen-based image edit. Its authors report 41,154 paired RealManip-40K examples. ManipEval covers geometry, appearance and physical plausibility, including depth and centroid errors [10]. DIRECT uses a reconstructed object proxy to control insertion pose, with geometric alignment during dataset preparation [11]. The 3DRAG project performs drag manipulation within a voxelized 3D representation and exports an edited asset [12]. These results substantially narrow the contribution one could claim for simply combining segmentation, depth and generation.

The unresolved comparison concerns **input budget**. A correct edit made with a supplied 3D translation demonstrates rendering control. Predicting that translation from a drop point, or recognizing when one more input would materially improve it, requires additional evidence. Our proposed evaluation measures both operations. We make no claim of field-wide priority for uncertainty-aware placement.

## 3. Task and reference system

Let $p_s$ be the source contact point and $p_t$ the target pixel. For fixed camera intrinsics, a front-facing feature of width $W$ at axial depth $Z$ has width $f_xW/Z$. The cutout transform for a mostly upright object is

$$s=Z_s/Z_t, \qquad p'=p_t+s(p-p_s).$$

A common multiplicative depth error cancels. An additive offset does not. For a horizontal support and a level camera with horizon row $h$, an alternative estimate is $s=(v_t-h)/(v_s-h)$. Both equations approximate an object by a plane at one representative depth. Large viewing-angle changes, articulated objects and substantial depth extent require richer rendering.

The implemented reference system accepts an object box and destination. MobileSAM supplies a binary mask, and a metric Depth Anything V2 Small model supplies an estimated axial depth map. Indoor and outdoor checkpoints are selectable. The source anchor is the bottom-center of the mask bounding box. The sampler uses unmasked positive finite depths from seven columns and four rows below each contact. It rejects fewer than four valid samples and rejects a 90th-to-10th percentile ratio above 1.25. Otherwise it uses the median. Big-LaMa fills the source region once per selection. During placement the renderer scales the original cutout and suppresses pixels behind visible scene depths at least approximately 5% nearer than the target. A contact-shadow control adds a soft ellipse. This approximation has no illumination estimate. The interface exposes the mask, metric array, clean plate, projected footprint, visibility mask, shadow and composite [13–15].

## 4. Why a consistent depth patch can fail

Consider two instructions for the same visible scene, the same selected object and the same endpoint. Under one instruction, the object should rest on a support at 3 m. Under the other, it should rest on the floor at 6 m behind the near surface. With $Z_s=9$ m, the desired scale factors are 3 and 1.5. If the instructions are withheld, the observations available to a deterministic editor are identical.

For candidate scales $a<b$, the smallest possible worst-case relative error occurs when the relative overestimate for $a$ equals the relative underestimate for $b$. Solving $s/a-1=1-s/b$ gives

$$s^*=2ab/(a+b),\qquad e^*=(b-a)/(a+b).$$

For $a=1.5$ and $b=3$, the minimax prediction is 2 and its error is one third. This bound applies to the constructed two-intention task under the specified relative loss. A model can learn which intention users select more often and lower average error under that distribution. Individual intent can still be unresolved. This result motivates asking about the surface only when plausible alternatives imply materially different scales.

## 5. Updated architecture

![Architecture for support-aware relocation. Blue boxes describe implemented processing. Amber boxes are proposed research components. The implemented reference path currently samples depth beside each contact and sends its ratio directly to projection.](architecture.png){width=79%}

**From the earlier architecture to the proposed one.** The earlier work used Modified CoAtNet for a scene foreground matte. Here an instance prompt determines what moves. A future boundary-refinement stage could retain fractional alpha for hair, spokes and motion blur. Compare it independently against the current binary cutout. The earlier alpha-guided depth refinement motivates excluding contaminated boundaries from support fitting. The earlier MPI represented a scene for camera change. Here a sparse set of candidate support surfaces near the destination serves a different purpose. Local source filling and depth-ordered blending remain applicable. Replace validation-set tuning of global plane scales with estimated support depth, an analytical scale law and a held-out decision threshold. In the earlier paper the full pipeline underperformed identity and a 1.1× crop on Wide2Long, and IWOA ranked last at the tested budget. Those findings justify keeping a simple baseline in every ablation [1].

**A. Generate candidate supports.** Input the instance mask, estimated depth, endpoint and, where available, calibrated intrinsics. Sample valid neighborhoods around the base and destination at several radii. Exclude the selected object and a narrow uncertainty band. Split candidate support regions at depth discontinuities and semantic boundaries. On each connected planar region fit $1/Z=au+bv+c$ robustly in image coordinates, intersecting the candidate plane with the target ray by evaluating its inverse depth there. Reject nonpositive depth or poorly conditioned fits. Limit extrapolation behind occluders using the observed extent and continuity of each region. Keep the source support and a second height level when the geometry admits both. For curved surfaces retain a local patch estimate with an uncertainty flag. If no support is credible, offer an explicit depth adjustment. Surface semantics and fitted support planes are proposed extensions.

**B. Estimate the consequence of a wrong choice.** For each candidate retain predicted contact depth, residual, spatial extent, distance to the nearest observed support pixel, occlusion fraction and continuity with the source. Rank candidates using these features and optional surface class. Fit a correctness or failure-probability model on labeled training scenes. Calibrate on disjoint scenes against the event “wrong support or relative width error above 10%.” The 10% tolerance is a proposed operating point. Report curves across tolerances. Resample points and contact locations to estimate uncertainty within each fit. Differences between candidate scales quantify disagreement between fits. These are distinct failure sources. Multiple precise fits can still imply different user intentions.

**C. Choose an action and expose its consequence.** Automatically place when validation predicts acceptable risk. Otherwise outline the candidate surfaces and request one reference tap on the intended surface. Recompute its depth at the original endpoint so the object stays at the requested image location. Permit an explicit depth choice for suspended objects. Log rejections, reference taps and manual resizing. Validate candidate recall separately: if the intended support is absent from the shortlist, an apparently calibrated ranker cannot recover it.

**D. Composite and audit.** Cache segmentation, scene geometry and the filled background outside the drag loop. Update the transform and preview for each destination. On release, update visibility and optionally refine seams, shadows and newly exposed content. Save the projected alpha before refinement and remeasure the final object footprint afterwards. This makes renderer drift distinguishable from a wrong support choice. The current POC implements cutout compositing, removal and a shadow approximation. Learned harmonization and the proposed audit require separate validation.

## 6. Experiments and results

### 6.1 Reprojection with known support

We reran the released benchmark. A colored disk moves between all 20 ordered distinct pairs from 2, 3, 4, 6 and 8 m in a 480 × 240 image. The horizon is at row 24. The source contact row is $24+384/Z$ and the reference diameter is $96/Z$ pixels. A threshold on the rendered disk defines its measured diameter as the span between extreme occupied pixel centers. The fixed-size control preserves the exact source span. The paper reports mean absolute percentage error across moves. Moves within one template are dependent.

| Geometry input | Mean diameter error | Maximum |
|---|---:|---:|
| Fixed source size | 80.21% | 300.00% |
| Exact support depths | 0.73% | 6.25% |
| Exact horizon | 0.73% | 6.25% |
| Horizon 10 px lower | 11.88% | 25.00% |
| Horizon 10 px higher | 2.50% | 8.33% |

The exact methods agree by construction. Their residual is consistent with interpolation and raster measurement. These scores demonstrate implementation behavior under supplied geometry. They do not estimate the accuracy of monocular depth on a real court.

### 6.2 Support ambiguity with noiseless depth

A second diagnostic isolates surface assignment. We supply 51 × 51 exact depth arrays, target pixel (25,25), a fixed source depth of 9 m and an empty exclusion mask. The floor is 6 m away. A narrow near surface at 3 m covers all 28 local samples. Two adjacent 8 × 4 side bands remain floor. A wide occluder covers the local and both side bands. In a mixed case three of seven contact columns contain near depths. The tables compare the POC sampler, the median of both side bands, and a simple test that asks whenever the POC rejects or the local and context depths differ by a factor greater than 1.25. Each entry is the relative scale error for the intended support. “Ask” denotes abstention before any simulated response. This disagreement test is an experimental ablation, separate from the proposed trained decision rule.

| Intended support and observation | Local | Side bands | Disagreement test |
|---|---:|---:|---:|
| Bare floor | 0% | 0% | 0% |
| Floor behind narrow obstruction | 100% | 0% | Ask |
| Near platform, identical depth input | 0% | 50% | Ask |
| Floor behind wide obstruction | 100% | 100% | 100% |
| Floor below mixed patch | Ask | 0% | Ask |

The local method accepts four of five cases, two incorrectly. Context alone accepts all five, also two incorrectly. The disagreement test accepts two cases, one incorrectly. Its lower coverage buys no reduction in the fraction wrong among accepted cases on this constructed set. It correctly exposes a specific ambiguity while retaining a confidently wrong wide-occluder result. A system evaluated only by counting corrected narrow-occluder cases would miss this failure. Frequencies in this table were chosen to demonstrate mechanisms and have no population interpretation.

### 6.3 Integration evidence

The released studio ran segmentation, metric depth, source filling, projection and export on a photographic sample. It estimated source and target depths of 8.57 m and 6.10 m, yielding a scale of 1.405. This photograph has no measured destination reference. It establishes execution of the complete chain. Four geometry regression checks cover enlargement, reverse overlap, a nearer occluder and invalid support depth. Synthetic and photographic evidence must remain distinguishable when citing these results.

## 7. Proposed comparative evaluation

**Data and ground truth.** Lock camera pose, focal length, focus and exposure. Photograph rigid marked objects at surveyed source and target positions plus a clean plate. Record optical-axis depth or convert measured range using calibration. Annotate visible and amodal extents where possible, contact points, support identity, and occluder masks. Include bare floors, tables, steps, thin occluders, wide occluders, missing contacts and objects without physical support. For ambiguous endpoints collect two task instructions with the same input but different reference placements. Give the instruction to the participant and keep it hidden from the automatic editor. Scene and object splits must prevent repeated interiors or identical assets from crossing training and final test sets. Use a pilot to estimate between-scene variance and determine the number of independent scenes for the confirmatory study.

**Comparisons and fairness.** Run three input budgets: endpoint only, endpoint plus one reference tap, and oracle support/transform. Compare fixed-size drag, manual pinch, horizon projection, the released local sampler, context-only selection and the proposed decision rule. Adapt BOOTPLACE regions to the target ray and disclose the conversion. Compare PhyEdit and GeoDiffuser on the subset they support. First supply identical transforms to isolate rendering, then record any extra input their native interfaces require. Compare DiffUHaul with both oracle target boxes and boxes produced by the shared predictor. A method given an oracle box has already received the target size. Keep it out of the endpoint-only ranking. ManipEval can complement paired captures subject to access, license and availability of the required annotations. Its released evaluation uses 200 items with eight seeds per item. Repeated draws for one item are dependent.

**Outcomes and decision criterion.** Primary geometric outcomes are support accuracy, width error and contact error normalized by reference diameter. At each threshold report coverage as automatic completions divided by all attempts, risk as failures among automatic completions, and end-to-end error after any allowed reference tap. Report missing supports, user time and cancellations as outcomes. Secondary metrics include visible-mask overlap, source-hole deviation from the clean plate, outside-edit change, appearance of object markings and blinded judgments of contact/shadow plausibility. If accurate geometry comes with unacceptable visual drift, the geometry and appearance results should reveal that tradeoff.

Counterbalance manual and assisted conditions within participants and randomize scene order. Record corrective gestures, extra taps, completion time and p50/p95 drag latency separately from model startup and final fill. Bootstrap confidence intervals by scene and account for repeated measures by participant. On the target phone report hardware, working resolution, memory and latency. An M4 Pro can host development experiments; its speed does not measure phone performance.

A result would support the central hypothesis if the proposed system reduces wrong-support and width error at matched automatic coverage on held-out ambiguous scenes, while lowering total interaction cost relative to manual resizing. Ablate surface fitting, semantic cues, alternative hypotheses, calibration and the extra tap independently. Also report the oracle-support result. If the gap to the oracle is small but the composite is poor, appearance synthesis is the limiting stage. If a single user tap reliably solves the task more cheaply than prediction, that interaction is a valid outcome.

## 8. Limitations and conclusion

The existing editor approximates objects as cutouts; it cannot faithfully reveal unseen sides or infer detailed cast shadows. A single view can hide a support entirely. Monocular depth can exhibit spatially varying bias, so a ratio can be wrong even on the correct surface. A plane fit with many inliers may simply describe the wrong object. Calibration will also depend on scene distribution, user population and labeling conventions. These constraints limit what a one-drag system can promise.

Across the reviewed work, geometric control, object insertion and generative completion have substantial precedents. Our diagnostic identifies a narrower problem with a measurable consequence: in the constructed ambiguous pair, a deterministic scale can be at least one third wrong despite noiseless depth. The next scientific test is whether an editor can detect enough of those cases, ask a useful question and improve final placement at a tolerable interaction cost. Real-scene comparative results and device measurements remain necessary for an empirical performance claim.

## Reproducibility and references

From the repository root run `python benchmark_scale.py` for section 6.1, `python benchmark_support.py` for section 6.2 and `python -m unittest -v` for the geometry checks. The studied studio and prior manuscript are available in [Auto-Image-Edit](https://github.com/vivekkumar1201/Auto-Image-Edit/tree/efc0fd9). The new diagnostic uses only NumPy and the existing support sampler.

1. *Alpha Guided Depth Aware Framework for Background Compression with Modified CoAtNet and Improved Walrus Optimization Algorithm*. Supplied manuscript, Fig. 1 and sections 3–4. Publication status unspecified.
2. O. Avrahami et al. DiffUHaul: A Training-Free Method for Object Dragging in Images. SIGGRAPH Asia, 2024. [Paper](https://arxiv.org/abs/2406.01594)
3. K. Pandey et al. Diffusion Handles: Enabling 3D Edits for Diffusion Models by Lifting Activations to 3D. CVPR, 2024. [Project](https://github.com/adobe-research/DiffusionHandles)
4. J. Yenphraphai et al. Image Sculpting: Precise Object Editing with 3D Geometry Control. CVPR, 2024. [Paper](https://arxiv.org/abs/2401.01702)
5. D. Winter et al. ObjectDrop: Bootstrapping Counterfactuals for Photorealistic Object Removal and Insertion. ECCV, 2024. [Paper](https://arxiv.org/abs/2403.18818)
6. R. Sajnani et al. GeoDiffuser: Geometry-Based Image Editing with Diffusion Models. WACV, 2025. [Paper](https://arxiv.org/abs/2404.14403)
7. G. Koo et al. FlowDrag: 3D-aware Drag-based Image Editing with Mesh-guided Deformation Vector Fields. ICML, 2025. [Paper](https://arxiv.org/abs/2507.08285)
8. H. Zhou et al. BOOTPLACE: Bootstrapped Object Placement with Detection Transformers. CVPR, 2025, pp. 19294–19303. [Project](https://github.com/RyanHangZhou/BOOTPLACE)
9. A. Abdelreheem et al. PlaceIt3D: Language-Guided Object Placement in Real 3D Scenes. ICCV, 2025. [Paper](https://arxiv.org/abs/2505.05288)
10. R. Xu et al. PhyEdit: Towards Real-World Object Manipulation via Physically-Grounded Image Editing. ACM Multimedia, 2026, pp. 12641–12650, per author citation. [DOI](https://doi.org/10.1145/3767308.3835046)
11. J. Gong et al. Direct 3D-Aware Object Insertion via Decomposed Visual Proxies. ICML, 2026, per author citation. [Paper](https://arxiv.org/abs/2606.06601)
12. 3DRAG: 3D-Native Object Drag Editing with Generative Models. ACM Multimedia, 2026, per author acceptance statement. [Paper](https://arxiv.org/abs/2610.13216)
13. C. Zhang et al. Faster Segment Anything: Towards Lightweight SAM for Mobile Applications. 2023. [MobileSAM](https://github.com/ChaoningZhang/MobileSAM)
14. L. Yang et al. Depth Anything V2. NeurIPS, 2024. [Metric checkpoints](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)
15. R. Suvorov et al. Resolution-robust Large Mask Inpainting with Fourier Convolutions. WACV, 2022. [LaMa](https://github.com/advimman/lama)
