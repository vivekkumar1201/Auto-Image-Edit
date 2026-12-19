---
title: "Support-Aware Object Relocation and Automatic Perspective Scaling from a Single RGB Image"
geometry: margin=0.95in
fontsize: 11pt
colorlinks: true
---

## Abstract

When a user moves an object towards the foreground of a photograph, the image displacement alone does not specify its new apparent size. A drop on a court and a drop on an intervening object can share an image coordinate while implying different physical depths. We present a working single-image editor that accepts an object gesture and a destination, extracts an instance mask, predicts metric depth, checks the local support, fills the vacated region and composites a scaled copy of the object. If visible surfaces imply conflicting depths, the editor requests a reference tap and fits a surface through the original destination ray. We evaluate projection with known geometry, support selection with ambiguous geometry, and execution on natural photographs. Across 20 synthetic disk translations, known-depth projection achieved 0.73% mean diameter error and 0.971 mask intersection over union. Fixed-size translation produced 80.21% and 0.308, respectively. On five constructed support cases the surface check accepted two automatically, including an incorrect decision behind a wide obstruction. Scripted reference taps resolved the other three. On two photographs the full model pipeline completed both edits and selected scale factors of 1.418 and 0.689. These photographic examples establish that the automatic workflow executes; physical size accuracy on real scenes requires paired captures at measured positions.

**Keywords** — single-image editing, object relocation, perspective scaling, support surfaces, monocular depth, interactive compositing

## 1. Introduction

Consider a basketball resting near the far end of a court. A user drags it closer to the camera. If the editor retains the ball's original pixel diameter, the result can look like a smaller ball placed nearby. Enlarging it according to the vertical drag distance alone also fails when the court slopes, the camera tilts or the destination lies on a different surface. The photograph supplies evidence about scene geometry, but the editor must associate the user's drop with a particular support.

Earlier work on background reprojection takes a wide-angle image and transforms its depth layers to approximate a longer-lens view while preserving the foreground [1]. That formulation motivates extracting a foreground representation, recovering newly exposed background and composing in depth order. Object relocation changes the geometry of the problem. The camera stays fixed, the selected instance moves and neighboring scene elements constrain its apparent size. A suitable physical reference would be a second photograph of the object at its destination taken by the same camera.

This study asks three questions. First, how accurately does the implemented renderer preserve projected object size when the correct depths are available? Second, can neighboring surfaces reveal a wrong local depth, and what does requesting help cost in automatic coverage? Third, can the same editor, starting from an RGB photograph and a gesture, produce and export a completed edit using pretrained models? Each question has a different unit of evidence. We evaluate the first on ordered geometric moves, the second on explicitly labeled support cases, and the third on complete photographic runs.

The contributions are an executable editor with inspectable intermediate outputs, a support check that can preserve the original drop coordinate while resolving a depth conflict, and a reproducible evaluation that separates projection, support selection and appearance synthesis. The pipeline uses existing pretrained weights. No model fitting or threshold optimization on these evaluation examples is reported.

## 2. Literature Review

**Object relocation and geometric control.** DiffUHaul uses localized diffusion, attention masking and feature sharing to move objects while preserving appearance [2]. Diffusion Handles uses a monocular depth surface to transform intermediate diffusion features under a specified 3D edit [3]. These methods highlight the importance of the input contract. Providing a target box can supply its desired width; providing a 3D transform can supply the desired depth displacement. Here the user provides an endpoint, leaving the system to determine scale.

**Removal, insertion and placement.** ObjectDrop uses counterfactual captures and bootstrapped supervision to model changes caused by adding or removing an object [4]. GeoDiffuser applies geometric transforms within diffusion attention and synthesizes disoccluded parts of an edited scene [5]. BOOTPLACE predicts plausible placement regions through a detection transformer trained with object-subtracted backgrounds [6]. A plausible placement and an intended placement can differ. For example, a nearby tabletop and the floor behind it may both admit an object at the chosen image coordinate.

**Integrated editing systems.** PhyEdit combines depth, camera geometry, interactive 3D manipulation and generative refinement. Its evaluation already addresses geometry, appearance and physical plausibility [7]. DIRECT uses a reconstructed object proxy to control 3D-aware insertion [8]. These are substantial precedents for geometry-guided generative editing. Our narrower question is how to expose uncertainty about the supporting surface during a low-input interaction. The experiments below compare controlled operating modes of our own renderer. They provide no cross-system performance ranking.

## 3. Proposed Methodology

### 3.1 Overview of the framework

The user presses on an object and releases at the desired location of its base. A point prompt selects the object. A box prompt is also available. After orientation correction, the image is resized to a maximum long edge of 1024 pixels. Both photograph demonstrations below use their original 500 × 500 working resolution. Segmentation and depth prediction feed two branches. The foreground branch computes the scale and projected footprint. The background branch fills the object's old location. At release, the editor tests visibility, blends the object into the recovered background and exports the composite. Model outputs are cached when the user changes only the destination.

![Single-image pipeline. A requested reference tap changes which support depth is used while preserving the original destination pixel.](framework.png){width=78%}

### 3.2 Instance extraction and metric depth

MobileSAM produces candidate masks from the selected point [9]. The implementation discards candidates missing the point or covering at least 98% of the frame, then selects the highest model score among those retained. The mask provides the cutout alpha. It is binary at extraction and becomes fractional at resampled edges. A metric Depth Anything V2 Small checkpoint predicts aligned axial depth $D$ [10]. Indoor and outdoor weights are selectable. All photographic results here use the outdoor checkpoint. The heatmap is for inspection; scale calculations use the floating-point depth array.

The source contact $a_s$ is the bottom-center pixel of the mask bounding box. A patch seven columns wide and four rows high directly below it supplies the median positive, finite, unmasked depth $Z_s$. A patch needs four valid samples and a 90th-to-10th percentile depth ratio no greater than 1.25. When the object touches the frame boundary or the source patch fails, the editor attempts a consistent band inside the object's lower mask. Thin supports, cast shadows included in the mask and partially cropped objects can bias this anchor.

### 3.3 Destination support and reference-tap resolution

At the destination $a_t=(u_t,v_t)$, the editor samples a second contact patch. It checks that depth against planes fitted in neighboring regions centered on either side of the drop. The neighborhood radius is the shorter image dimension divided by 64, rounded and clipped to 4–16 pixels. In each region, connected samples must have depths within a factor of 1.18 of the seed depth. A least-squares fit models inverse depth as an affine function of image coordinates,

$$D(u,v)^{-1}=b_0+b_1 u+b_2 v. \qquad (\mathrm{1})$$

For a planar surface in a pinhole camera this form follows by substituting the viewing ray into the plane equation. The implementation uses centered, radius-normalized coordinates, requires at least 12 samples and a full-rank design, and rejects a fit with more than 5% relative residual at the 90th percentile. It also rejects nonpositive predictions and excessive extrapolation in depth.

If a usable neighboring plane and the local patch disagree by a factor greater than 1.25, or the destination patch fails, the editor requests a tap on nearby visible support. It fits that region and evaluates Eq. (1) at the original drop. An unusable reference prompts another choice. If local depth is consistent and no usable plane contradicts it, the editor proceeds. This last condition matters: a wide foreground obstruction can hide *all* evidence of another surface. The thresholds implement a geometric decision rule, with no learned probability of correctness.

### 3.4 Anchored scaling and visibility

Let a small front-facing feature of physical width $W$ project to pixel width $w$ at axial depth $Z$ under a fixed focal length $f_x$ in pixels. With source and destination depths $Z_s$ and $Z_t$,

$$w=f_x W/Z,\qquad s=Z_s/Z_t,\qquad p'=a_t+s(p-a_s). \qquad (\mathrm{2})$$

Here $p$ and $p'$ are the source and destination image coordinates of an object pixel. Equation (2) maps the source contact exactly to the specified target. A common multiplicative depth factor cancels; spatially varying depth bias can change the scale. For the level-camera, flat-floor baseline, the corresponding ratio is $s=(v_t-h)/(v_s-h)$, where $h$ denotes the horizon row. A small horizon error can appreciably alter the scale of a distant source.

The renderer warps premultiplied object colors and alpha. Outside the source mask, a scene pixel with $0<D(p')<0.95Z_t$ occludes the corresponding cutout pixel. One target depth represents the entire object. The approximation permits inexpensive feedback, but cannot expose the previously hidden side of an object or model the depth extent of a long object.

### 3.5 Background reconstruction and final composition

Big-LaMa fills an expanded source mask [11]. The dilation radius is 2.5% of the larger object-box dimension, rounded and clipped to 2–12 pixels. Only pixels within the expanded region receive generated background values. If $C_w$ is the warped premultiplied object color after visibility testing, $\alpha_v$ its visible alpha and $B$ the clean plate, the final color is $C_w+(1-\alpha_v)B$. An optional blurred ellipse approximates contact darkening; it was disabled in both photographic experiments. Source shadows or an unsegmented part extending beyond the removal region can survive in the final image.

## 4. Experiments and Results

### 4.1 Experimental setup

**Experiment A — controlled projection.** A 480 × 240 image contains a colored disk on a uniform background. At depth $Z$ its independent reference rendering has radius $48/Z$ pixels and a contact row of $24+384/Z$. Five depths (2, 3, 4, 6 and 8 m) produce 20 distinct ordered pairs: ten approaching and ten receding. Source and target contact columns are 90 and 320. Each condition uses the same disk, supplied binary mask, clean background and destination. The reference is drawn directly at target size. Methods differ only in the scale used for resampling. Supplied depth is constant on each half of the image, representing the source and destination patches. These tests isolate the geometry and resampling stages. They bypass learned segmentation, monocular depth and background synthesis.

**Experiment B — support ambiguity.** Five deterministic cases use 51 × 51 depth arrays, a labeled intended surface, a source contact depth of 9 m and a destination at (25,25). The floor is at 6 m and the nearer surface is at 3 m. In one pair of cases all observed depths are identical and only the intended support differs. The wide-obstruction case covers both the local and adjacent samples. The mixed case has near depths in three of seven contact columns. We compare the original local sampler, the current studio's neighbor-plane check, and that same check with an oracle reference tap **only when requested**. The tap is scripted from the fixture label. This measures recoverability given a correct cue. No human participant supplied it.

**Experiment C — photographic execution.** We processed two 500 × 500 RGB photographs from the Torchvision gallery. Each run used one source point and one drop coordinate. Neither run received a mask, supplied depth, clean background or physical measurement. We recorded the output of each stage, its server-side wall time and the model-derived scale. The files have no destination photograph showing the same dog at the desired location. Seven separate regression tests cover projection, overlap, nearer occluders, invalid inputs and support choices. They serve as software checks.

### 4.2 Evaluation metrics

**Projected diameter error (lower is better).** In the synthetic image let $w_i^*=96/Z_{t,i}$ be the reference diameter in pixel-center units. We threshold the edited red channel above 150 and measure the difference between the largest and smallest occupied column indices. For $N$ moves the mean error is

$$E_w=\frac{100}{N}\sum_{i=1}^{N}\frac{|\hat w_i-w_i^*|}{w_i^*}. \qquad (\mathrm{3})$$

A fixed-width object moved to a smaller target can incur an error above 100%. We report directions separately to expose this asymmetry. The percent error of the **scale factor** in Experiment B instead compares $\hat s$ with $s^*=9/Z_{\mathrm{intended}}$ before rasterization.

**Mask intersection over union (IoU, higher is better).** With predicted destination mask $P_i$ obtained by the same threshold and directly drawn reference mask $G_i$, the score is $|P_i\cap G_i|/|P_i\cup G_i|$. We average per-move IoU. It measures silhouette overlap and penalizes both incorrect extent and incorrect placement.

**Peak signal-to-noise ratio (PSNR, higher is better).** We evaluate appearance locally. Each method uses the identical 69-column by 76-row window around a given destination, with columns $u_t-34$ through $u_t+34$ and rows $v_t-64$ through $v_t+11$. Let $K$ be the number of RGB scalar values across all such windows, and let $I$ and $J$ be the edited and reference values in the range 0–255. We pool squared errors before conversion to decibels:

$$\mathrm{MSE}=\frac{1}{K}\sum_k(I_k-J_k)^2,\qquad
\mathrm{PSNR}=10\log_{10}(255^2/\mathrm{MSE}). \qquad (\mathrm{4})$$

This choice avoids allowing a largely unchanged full frame to dominate the result. Window dimensions are held fixed across all methods and moves.

**Structural similarity (SSIM, higher is better).** In the same window, we convert both RGB images to 8-bit grayscale. For an 11 × 11 Gaussian window with standard deviation 1.5 pixels, compute weighted means, variances and covariance and evaluate [12]

$$\mathrm{SSIM}(x,y)=
\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}
{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}, \qquad (\mathrm{5})$$

where $C_1=(0.01\cdot255)^2$ and $C_2=(0.03\cdot255)^2$. We average valid windows, excluding the five-pixel perimeter, then average the per-move scores. In these disk stimuli SSIM, PSNR and IoU are largely driven by the same boundary mismatch. Agreement among them is not independent evidence of perceptual realism.

**Automatic coverage, selective risk and cue burden.** If $A$ is the set accepted without a reference tap and $N$ the number attempted, coverage is $|A|/N$. Selective risk is the fraction of $A$ whose relative scale error exceeds 10%. We report risk only when $|A|>0$. Cue burden is the number of requested reference taps per attempted case under successful one-tap resolution. Reporting the denominator prevents a method from appearing accurate simply by refusing difficult edits.

**Execution cost.** For Experiment C we record elapsed server time within each stage in seconds. The first run loads models into a new process, while the second reuses them. Model loading, preprocessing and inference can all enter a stage time. HTTP transfer, PNG download and display time are outside the timers. The resulting values are observations from two runs, not device latency percentiles. We do not assign full-reference image-quality scores to unpaired real photographs.

### 4.3 Main quantitative comparison

**Table 1. Synthetic projection accuracy across the same 20 moves.** Arrows indicate the preferred direction. PSNR is pooled over the destination windows. Columns after width use the independently rendered target disk.

| Scale supplied to renderer | Width error ↓ | IoU ↑ | PSNR (dB) ↑ | SSIM ↑ |
|:---|---:|---:|---:|---:|
| Fixed source size | 80.21% | 0.308 | 15.49 | 0.764 |
| Source and target depths supplied | 0.73% | 0.971 | 31.99 | 0.973 |
| Correct horizon, row 24 | 0.73% | 0.971 | 31.99 | 0.973 |
| Horizon 10 px lower, row 34 | 11.88% | 0.837 | 24.22 | 0.910 |
| Horizon 10 px higher, row 14 | 2.50% | 0.864 | 25.68 | 0.926 |

The correct horizon and supplied-depth methods generate identical scale factors by construction. Residual error arises when the source disk is interpolated and its boundary is remeasured. The 0.73% value describes that rendering experiment. It provides no estimate of DA-2's error on a photograph.

### 4.4 Sensitivity and ablation studies

**Scale and horizon.** Fixed-size translation yielded 47.08% mean width error on the ten approaching moves and 113.33% on the ten receding moves. With supplied depths these values were 1.46% and 0.00%. Exact diameter in the latter subset does not imply pixelwise identity: two raster masks can have the same horizontal span and different boundaries. Moving the horizon down ten pixels increased overall width error to 11.88%. At the farthest source, the distance of the contact row below the true horizon is only 48 pixels, so ten pixels materially change the denominator of the scale ratio.

**Local versus neighboring support.** Table 2 applies the actual studio rule to controlled depth inputs. Entries give pre-render scale error. “Ask” is the automatic decision to request a reference tap.

| Case and intended support | Local sampler | Studio, automatic | Studio with cue on request |
|:---|---:|---:|---:|
| Bare floor | 0% | 0% | 0% |
| Floor behind narrow obstruction | 100% | Ask | 0% |
| Near platform, identical observation | 0% | Ask | 0% |
| Floor behind wide obstruction | 100% | 100% | 100% |
| Floor at mixed contact | Ask | Ask | 0% |

The local sampler's automatic coverage was 4/5 and its selective risk was 2/4. The studio's coverage was 2/5 and its selective risk was 1/2. The neighbor check identified a narrow obstruction but also requested help in the corresponding near-platform case. On this fixture set the fraction wrong among accepted cases remained 50%. With correct scripted cues in three cases, four of five final scales matched the intended support within numerical precision. The cue burden was 3/5. These counts characterize selected mechanisms. The case frequencies cannot be used to infer field failure rates.

### 4.5 Photographic results and computational cost

![Two complete edits. From left to right each row shows the original RGB photograph, predicted instance mask, depth visualization, reconstructed background and final composite. The first object moves closer and the second moves farther away. Bright depth-map colors denote nearer predictions within that image.](photographic-results.jpg){width=100%}

**Table 3. Full pipeline, single-point segmentation, shadow option disabled.** Coordinates use the upper-left origin. Depths and scale are model-derived outputs.

| Photograph | Source point | Drop | Source depth | Target depth | Scale |
|:---|---:|---:|---:|---:|---:|
| Dog 1, woodland | (291, 300) | (156, 443) | 8.654 m | 6.101 m | 1.418× |
| Dog 2, enclosure | (285, 340) | (48, 350) | 6.204 m | 8.999 m | 0.689× |

Both cases completed automatically. In the first image, the projected dog grows and the forest floor is filled at its former location. In the second, the dog shrinks and approaches the left image boundary. The sampled background and true cast shadow behind the original dog are unknown. The reconstructed texture can be inspected in the clean-plate column, but a visually plausible patch is insufficient evidence that the original scene was recovered. The working interface exposes this intermediate image so that removal artifacts can be distinguished from scale errors. The [photograph sources are available in the Torchvision gallery](https://github.com/pytorch/vision/tree/4174d08e42fb04453a373a1208bb086913347adf/gallery/assets).

**Table 4. Server-side stage times on an AMD EPYC 9V74 cloud CPU, four PyTorch threads.** Each column represents one run. Image dimensions were 500 × 500. The first run includes first-use model initialization.

| Stage | Dog 1, first use (s) | Dog 2, cached models (s) |
|:---|---:|---:|
| Object mask | 3.726 | 1.000 |
| Depth prediction | 0.901 | 0.569 |
| Source filling | 4.762 | 2.240 |
| Placement and composition | 0.017 | 0.019 |

Filling the old location took the longest in both runs. A second placement of the same selection can reuse the mask, scene depth and clean plate. Table 4 measures one final composition per image. Sustained drag frame rate, memory, battery consumption and phone performance require separate measurements.

### 4.6 Discussion and limits of the evidence

A drop pixel can correspond to distinct valid outcomes even if the visible depth is exact. For a 9 m source, placing the object at 3 m requires 3× scale, whereas a floor at 6 m requires 1.5×. If both intentions have identical input, the single scale minimizing worst-case relative error is 2×, with one-third relative error under either intention. Neighboring depth can reveal the conflict in some scenes. A correctly supplied reference tap provides information about intent, and the wide-obstruction case illustrates when the decision rule fails to request it.

The experiments share two limitations. First, the synthetic moves reuse one object and scene template. There is no statistical basis for treating them as twenty independent photographs or for claiming significance against other editors. Second, the photographic runs lack physically measured targets. In particular, an inter-image comparison with PSNR, SSIM or LPIPS would confound intended scene change with reconstruction error if the original upload were used as the reference.

A confirmatory study should capture a locked-camera source, the same physical object at each destination, and an empty plate. Record axial depth, support identity, contact points and object masks. Split locations and object instances before any threshold tuning. Score projected width and visible IoU on the object, background fidelity on the vacated region, and changes outside the edit. Compare fixed-size placement, manual pinch, automatic support and reference-assisted placement with identical selections and endpoints. Record extra taps, failed attempts and completion time. For comparisons with a generative editor, distinguish whether each method receives a drop pixel, target box or oracle 3D transform. These data would test the claimed interaction benefit and the accuracy of the learned stages separately.

## 5. Conclusion

A single RGB photograph and a drag gesture suffice to execute segmentation, depth-guided scaling, source filling and final composition in the implemented editor. Controlled references show that known geometry preserves disk extent substantially better than fixed-size translation. A second experiment isolates the more difficult decision: the neighbor-plane check detects some conflicting supports but accepts a completely occluded wrong surface. The measured contribution is an inspectable, reproducible editing system with a working reference-tap mechanism and a documented failure case. Establishing real-world placement accuracy and user benefit now depends on paired physical captures and comparative trials.

## Reproducibility

The studied editor is [Auto-Image-Edit, commit 1ff8b81](https://github.com/vivekkumar1201/Auto-Image-Edit/tree/1ff8b81). From the repository root, with dependencies installed, run the accompanying evaluator with the repository on the Python path. For example, run `PYTHONPATH=. python paper/single-photo/evaluate.py` for Experiments A and B. Supply the path to Torchvision's gallery image *dog2.jpg* as a positional argument to run Experiment C with the installed model weights. The woodland image is bundled in the repository. The evaluation folder includes the per-move CSV, support-case CSV and photographic run JSON. Timings vary with hardware and cache state.

## References

1. *Alpha Guided Depth Aware Framework for Background Compression with Modified CoAtNet and Improved Walrus Optimization Algorithm*. Supplied manuscript, sections 3–4.
2. O. Avrahami et al. DiffUHaul: A Training-Free Method for Object Dragging in Images. SIGGRAPH Asia, 2024. [Paper](https://arxiv.org/abs/2406.01594)
3. K. Pandey et al. Diffusion Handles: Enabling 3D Edits for Diffusion Models by Lifting Activations to 3D. CVPR, 2024. [Project](https://github.com/adobe-research/DiffusionHandles)
4. D. Winter et al. ObjectDrop: Bootstrapping Counterfactuals for Photorealistic Object Removal and Insertion. ECCV, 2024. [Paper](https://arxiv.org/abs/2403.18818)
5. R. Sajnani et al. GeoDiffuser: Geometry-Based Image Editing with Diffusion Models. WACV, 2025. [Paper](https://arxiv.org/abs/2404.14403)
6. H. Zhou et al. BOOTPLACE: Bootstrapped Object Placement with Detection Transformers. CVPR, 2025. [Project](https://github.com/RyanHangZhou/BOOTPLACE)
7. R. Xu et al. PhyEdit: Towards Real-World Object Manipulation via Physically-Grounded Image Editing. ACM Multimedia, 2026. [DOI](https://doi.org/10.1145/3767308.3835046)
8. J. Gong et al. Direct 3D-Aware Object Insertion via Decomposed Visual Proxies. ICML, 2026, per author citation. [Paper](https://arxiv.org/abs/2606.06601)
9. C. Zhang et al. Faster Segment Anything: Towards Lightweight SAM for Mobile Applications. 2023. [MobileSAM](https://github.com/ChaoningZhang/MobileSAM)
10. L. Yang et al. Depth Anything V2. NeurIPS, 2024. [Metric checkpoints](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)
11. R. Suvorov et al. Resolution-robust Large Mask Inpainting with Fourier Convolutions. WACV, 2022. [LaMa](https://github.com/advimman/lama)
12. Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli. Image Quality Assessment: From Error Visibility to Structural Similarity. IEEE Transactions on Image Processing, 13(4), 600–612, 2004. [DOI](https://doi.org/10.1109/TIP.2003.819861)
