# How Large Should the Object Be? Predicting Apparent Scale from a Drag

**Research article · Computer vision and image editing**

## Abstract

A single drag specifies where an object should land in a photograph, but leaves its apparent size unspecified. We predict the change in width from the local log depth ratio and the vertical displacement normalized by image height. We test 162 directed moves from 100 ReS photo pairs, holding out both directions of each pair together. With supplied masks, calibration reduces mean absolute percentage width error from 41.13% at fixed size to 30.46%. With point-prompted MobileSAM it reduces error from 73.31% to 61.22%. A simpler cursor-depth rule with a fixed-size fallback yields 30.16% and 61.66%, respectively. Source selection has a larger effect. Replacing the simulated click with a box extending 10% beyond the annotated source on each side reduces calibrated error from 61.22% to 35.00%. On the 58 moves requiring enlargement above 10%, it falls from 53.31% to 25.06%. In 34 box edits, compared with 68 point edits, more than a tenth of the original object lies outside both edited regions. These results identify selection as a major source of error and quantify the benefit of extra source information under simulated interaction.

**Keywords** · image editing, object relocation, monocular depth, perspective scaling, evaluation

## 1 Introduction

A basketball occupies a small region at the far end of a court. A user selects the ball and drops it near the camera. Leaving its diameter unchanged makes it look like a different object. Asking the user to draw the target box gives the editor the answer to the sizing problem. A single drop point leaves the editor responsible for finding that answer.

There are two distinct sources of uncertainty. Monocular predictions can disagree with the physical depth of the support surface. Even perfect visible depth can describe the wrong surface. A bench occupying the drop pixel may hide the court on which the user wants the ball to rest. Both destinations project onto the same image coordinate. A system can therefore execute a geometric transformation accurately and still produce the wrong result for the user.

We ask how much of the observed width change can be predicted with the source image, a selection and a destination point. We study the contribution of two cues under the same renderer, test the impact of replacing annotated selections with a simulated click, and audit the role of partial visibility in evaluation. The empirical contribution is a paired comparison of these choices, including failed placements and the effects of changing the error criterion. The scope is apparent scale under constrained input. Physical object size and user intent require further observations.

\newpage

## 2 Related work

### 2.1 The information supplied to an editor

GeoDiffuser [1] uses the desired transformation to modify shared attention features during diffusion. Its mean-distance metric checks how closely foreground correspondences follow the specified transformation. PixelMan [2] copies source pixels to the new location and anchors synthesis to the manipulated image. Its resizing procedure interpolates pixels according to the resizing scale. Its evaluation of source identity motivates our explicit audit of selection quality. In both cases, the requested operation can already contain information about the desired extent.

PhyEdit [3] unprojects selected pixels, applies a specified three-dimensional translation and projects the points into a conditioning image. The editor receives the source and preview together. During training a depth loss on the decoded image augments the flow-matching objective. Table 3 of that paper reports that reference-aware training reduces normalized Chamfer distance from 46.31 to 18.93 with a preview, compared with 55.38 to 52.93 without one. This interaction motivates testing the two geometric cues separately before attributing a benefit to their combination.

**Table 1. What is known at the time of editing.** Inputs refer to the relevant task in each work. The evaluation targets differ across rows.

| Approach | Spatial information available | Quantity of interest |
|:---|:---|:---|
| GeoDiffuser [1] | 2D or 3D transform controls | Following a specified transformation |
| PixelMan [2] | Displacement for moves, scale for resizing | Appearance and scene consistency |
| PhyEdit [3] | 3D translation and projected preview | Position, depth, identity and plausibility |
| BOOTPLACE [5] | Background and compositing object | Plausible candidate regions |
| This study | Selection and one destination pixel | Width at the requested location |

### 2.2 Placement, appearance and novelty

ReS [4] supplies photographic pairs in which the subject changes position. This makes image-space comparison possible even when camera-space distances are unavailable. BOOTPLACE [5] formulates placement as detection and associates objects with suitable regions. The broader compositing literature already treats translation and scaling as placement variables [6]. Diffusion Handles [7] shows how depth can guide image manipulation through lifted features. ObjectDrop [8] uses before-and-after captures to learn the appearance consequences of removal and insertion.

The connection to prior work goes back to Photo Clip Art [15], which used scene geometry to guide object insertion. FlowDrag [16] converts sparse inputs into a dense deformation field with a 3D mesh. Its concern with deformation is complementary to predicting one global scale for a rigid cutout.

These precedents limit the novelty claim. The pinhole ratio, learned placement, segmentation and inpainting are established. Our focus is a small endpoint-conditioned predictor with a shared visibility renderer, evaluated under paired directions, multiple selection prompts and two conventions for the target extent. We also ask whether the benefit of a more informative source selection exceeds that of changing the scale predictor. We make no priority claim for linear calibration or for automatic resizing in general.

\newpage

## 3 Method

### 3.1 Inputs and geometry

Let $I$ denote the source photograph, $M$ the binary selection and $q=(u_t,v_t)$ the requested base point. We take $p=(u_s,v_s)$ at the bottom center of the selection's axis-aligned bounding box. For a front-facing rigid width $W$ under fixed focal length $f$, projected width is $w=fW/Z$ at axial depth $Z$. Under unchanged orientation and negligible depth variation across the object, the ideal scale is

$$s^*=w_t/w_s=Z_s/Z_t. \qquad (1)$$

The approximation becomes less reliable under rotation, nonrigid motion or changes in which parts of the object are visible. At inference, MobileSAM [9] predicts $M$ from a point or box. Metric Depth Anything V2 Small [10] produces a positive depth map $D$. A common multiplicative depth bias cancels in (1). Spatially varying bias and additive offsets generally survive.

![The calibrated path in Relocation Studio. A drag selects a dog and specifies its new base. The foreground branch computes scale and visibility. Big-LaMa fills the expanded removal region in the background branch. The two branches meet at alpha compositing. The numbers are predictions from the deployed all-pairs fit on the Torchvision gallery sample [12].](architecture.png){width=100%}

### 3.2 Calibrating apparent width

At each endpoint we take the median positive depth over seven columns centered on the point and five rows beginning at the point, clipped at image boundaries. Write these two estimates as $d_s$ and $d_t$. The same sampler is applied at each end. This choice admits samples from foreground pixels and can fail near overlapping surfaces. For image height $H$, define

$$r=\log(d_s/d_t),\quad h=(v_t-v_s)/H,\quad \hat{s}=\exp(ar+bh). \qquad (2)$$

Downward motion on a receding ground plane often corresponds to approach. The second term tests how much of that tendency transfers across photographs. A zero intercept fixes the scale at one for zero displacement. Exchanging the endpoints on a fixed depth map negates both features and yields the reciprocal scale. A reverse edit in another photograph can have a different depth map and a different selection. We measure that discrepancy explicitly.

\newpage

### 3.3 Estimation and rendering

For training pair directions $i$, we regress $y_i=\log(w_{t,i}/w_{s,i})$ on $(r_i,h_i)$ by ordinary least squares. Both widths in the fit come from annotations. Each direction contributes one observation, so a bidirectional pair carries twice the training weight of a one-way pair. We fit one model using each feature alone and one using both. The model receives no scene identifier, object category, target photograph or target width at inference. The destination coordinate itself is simulated from a target annotation, a source of geometric information considered in Section 5.

For source pixel $x$, an isotropic affine warp maps it to $q+\hat{s}(x-p)$. We bilinearly warp premultiplied color $IM$ and opacity $M$ together. Write the warped quantities as $C$ and $A$. For pixels outside the original source mask, we suppress both when $D(x)<0.95d_t$. We use the unadjusted destination depth in this comparison. Altering the empirical width predictor therefore leaves the occlusion threshold unchanged for a fixed depth sampler. The renderer treats the object as a flat layer.

Big-LaMa [11] operates on a dilated source mask. The dilation radius is 2.5% of the larger source-box dimension, rounded and clipped to 2–12 pixels. We retain the source outside the hole. With restored background $B$, the final image is $C+(1-A)B$ after visibility filtering. The optional contact shadow is disabled for this study.

### 3.4 Ambiguity and the earlier support check

Consider a source depth of 9 m. At the same pixel, a surface at 3 m gives a scale of 3, while a floor at 6 m gives 1.5. For two plausible scales $l<u$, the single estimate minimizing the larger relative error equates $s/l-1$ and $1-s/u$. Thus

$$s_{\mathrm{minimax}}=2lu/(l+u),\qquad e_{\mathrm{minimax}}=(u-l)/(u+l). \qquad (3)$$

In this example even the best single compromise incurs a worst-case error of one third. The bound assumes identical observations and two equally admissible actions. It says nothing about their frequency in natural photographs.

The earlier editor samples a patch just below each base, excluding the source selection. At the destination it compares the estimate against inverse-depth planes fitted to nearby connected surfaces. A mixed patch or a depth ratio above 1.25 between plausible estimates triggers a reference request. A tap identifies a surface to extrapolate to the original drop. This rule and the calibrated rule are separate editor options. The calibrated rule always returns a scale for valid inputs and has no mechanism for recovering unobserved intent.

\newpage

## 4 Experiments

### 4.1 Paired data and controls

We use the 162 directed tasks distributed with PixelMan [2,13] from the 100 photographic pairs of ReS [4]. Sixty-two pairs contribute both directions. Each image is resized to a long edge of 384 pixels using area interpolation. We resample masks by nearest neighbor. The scene model is fixed to the outdoor checkpoint across mixed scenes to avoid selecting a model with reference information. The deployment editor also supports indoor depth. We evaluate two source selection conditions.

**Annotated selection.** The supplied source mask isolates scale and placement from selection error. **Point selection.** We simulate one positive click at the maximum of the source mask's Euclidean distance transform, using OpenCV's five-pixel approximation. MobileSAM selects the highest-scored proposal containing that click and covering less than 98% of the image. This is a deterministic test of model behavior under a favorable cue. User click distributions remain unknown.

We found 38 directions with a separate full-object (amodal) target mask. For these we use its box for width and endpoint, and the visible annotation for overlap. For all other directions we use the available visible box. No source direction has a separate amodal mask. A second run uses visible boxes throughout. A target-derived base is a proxy for the user's gesture. This changes PixelMan's original displacement protocol and avoids giving the editor a target box or requested size. Training uses widths from other pairs. At test time the model sees only the source-derived cues and destination coordinate.

### 4.2 Splits and metrics

Pair $j$ is assigned to fold $(j-1)\bmod 5$. Each fold has 20 pairs and the five folds contain 32, 32, 36, 31 and 31 directed tasks. We fit using the other four folds and reuse the fitted coefficients for both source selection conditions. The earlier support experiments informed the design, so this is exploratory cross-validation. Locations can recur across folds. A separate deployment fit on all 162 directions is excluded from the performance tables.

Let $\rho=\hat{s}w_s/w_t$ using the selected source width and the reference destination width. We report mean and median $100|\rho-1|$ before clipping, mean $|\log\rho|$ to weight reciprocal errors equally, and hits with $|\rho-1|\leq0.1$. All 162 attempts enter the hit count. Conditional means include completed moves. The visible prediction thresholds the renderer's final opacity at 0.5. Mask IoU is intersection over union with the visible target mask. Distance-IoU (DIoU) subtracts the squared center distance divided by the squared enclosing diagonal from visible box IoU [14]. Contact displacement measures the distance from the visible predicted box base to the supplied drop. It captures occlusion and clipping effects, since the geometric anchor itself is constrained.

\newpage

### 4.3 Main comparison

**Table 2. Held-out predictions on ReS.** Error columns are percentages. Lower error and higher hit count, IoU and DIoU are better. The first six rules in each block return a result for every move. The last two rows describe subsets. Cursor uses the original source support sampler and the drop pixel's depth. Cursor + fallback keeps unit scale if source sampling fails. Raw ratio uses identical median patches at both endpoints.

| Selection and rule | Done | Mean | Median | Hits | IoU | DIoU |
|:---------------------|-----:|------:|-------:|-----:|-----:|------:|
| **Annotated mask** | | | | | | |
| Fixed size | 162 | 41.13 | 26.59 | 30 | .432 | .559 |
| Cursor + fallback | 162 | 30.16 | 16.72 | 48 | .501 | .638 |
| Raw ratio | 162 | 31.79 | 17.01 | 52 | .495 | .635 |
| Depth fit | 162 | 31.03 | 14.69 | 64 | .502 | .647 |
| Vertical fit | 162 | 33.04 | 19.90 | 41 | .484 | .625 |
| **Two-cue fit** | **162** | **30.46** | **16.11** | **54** | **.507** | **.651** |
| Cursor | 161 | 30.25 | 16.79 | 48 | .503 | .638 |
| Support check | 137 | 29.69 | 16.91 | 44 | .521 | .652 |
| **MobileSAM** | | | | | | |
| Fixed size | 162 | 73.31 | 32.51 | 30 | .369 | .438 |
| Cursor + fallback | 162 | 61.66 | 29.39 | 32 | .393 | .464 |
| Raw ratio | 162 | 63.81 | 29.22 | 34 | .394 | .468 |
| Depth fit | 162 | 64.43 | 28.60 | 40 | .405 | .479 |
| Vertical fit | 162 | 62.46 | 29.37 | 29 | .396 | .469 |
| **Two-cue fit** | **162** | **61.22** | **29.29** | **35** | **.406** | **.481** |
| Cursor | 158 | 53.38 | 27.77 | 32 | .402 | .471 |
| Support check | 127 | 44.37 | 27.02 | 29 | .433 | .494 |

With annotated masks, the two-cue fit reduces average width error by 10.68 percentage points relative to fixed size. With MobileSAM the reduction is 12.10 points, yet only 35 of 162 edits fall within 10% of the requested width. Large relative errors inflate the mean for small targets. Mean absolute log error also improves, from .336 to .265 with annotations and from .598 to .550 with MobileSAM.

The support check returns 127 MobileSAM edits with mean error 44.37%. On those same 127 cases, the two-cue model obtains 42.96%. Its 61.22% overall error includes the 35 harder cases that the support check excludes. Equal denominators materially change the interpretation of the results.

\newpage

### 4.4 Matched comparisons and ablations

![Two-cue error minus baseline error on common completed moves. Negative values favor the two-cue model. Bars are 95% percentile intervals from 10,000 bootstrap replicates, resampling whole pairs with their available directions. The seed is 2026.](contrasts.png){width=100%}

The interval for the difference against fixed size is [−18.46, −4.00] percentage points with annotations and [−23.28, −2.96] with MobileSAM. Against cursor depth with fallback, the respective differences are +0.30 [−2.86, +4.15] and −0.44 [−4.12, +3.43]. The data leave the ordering of these full-coverage depth methods uncertain. Intervals condition on the out-of-fold predictions. They omit refitting variability and possible dependence between different pairs from the same location.

**What does vertical motion add?** Across folds, the fitted depth coefficient ranges from .332 to .645 and the vertical coefficient from .418 to .628. The two-cue fit reduces annotation mean error by 0.58 points relative to depth calibration alone. Its median error rises by 1.42 points and it loses ten hits. The depth-only fit therefore has an advantage under the observed hit criterion.

**Does the object return to its original size?** For the 62 bidirectional pairs, we compute the mean absolute log product of the forward and reverse scales. With annotations, raw depth gives .1110 and the two-cue fit .0652. With MobileSAM, the two values are .2258 and .1867. Fixed size always scores zero on this test. Thus reciprocal consistency alone cannot establish correctness.

**Sensitivity to endpoint precision.** Perturbing each drop by five pixels separately left, right, up and down, with boundary clipping, yields 648 perturbed requests per selection regime. Keeping the original width reference, two-cue mean error is 30.24% with annotations and 60.78% with MobileSAM. These averages describe small coordinate offsets. They cannot establish robustness to selecting a different surface.

\newpage

### 4.5 Where the errors occur

![The first four directed tasks in release order. Each row shows source, photographed destination, fixed size with the supplied mask, calibrated placement with that mask, and calibrated placement with MobileSAM. All three edits use Big-LaMa. ReS images from Wang et al. [4] via the PixelMan release [13].](gallery.jpg){width=100%}

In the first row the chair changes visible shape between photographs. The click-based version also selects a different extent from the annotated cutout. In the second and third rows the same laptop moves between a seat and the floor. The warp preserves its source orientation, while the photographs show changes in pose. In the last row a small translation produces a visually modest change. These cases show why a width estimate cannot stand in for a perceptual realism judgment.

**Selection audit.** In 71 of 162 tasks the point-selected box width differs from the annotated source width by over 25%. Mean two-cue error is 109.55% in that subset and 23.51% in the other 91. The split is diagnostic. It uses annotation information unavailable to the running editor, and the source width participates in the error formula. A larger or smaller selection can also move the source anchor and change both cues.

**Target audit.** Using visible target boxes for the endpoint, training label and width reference throughout gives mean errors of 45.12% for fixed size and 32.90% for calibration with annotated selection. For MobileSAM the corresponding values are 74.00% and 60.93%. The full-mask protocol changes several quantities jointly. The difference cannot be attributed solely to the width denominator.

\newpage

### 4.6 Image preservation and removal

The geometry pass evaluates opacity with blank color buffers. As a separate check we run the full RGB pipeline under the primary protocol on a Linux x86-64 CPU using PyTorch 2.7.1, ONNX Runtime 1.22.1 and OpenCV 4.11. We reuse source depth and masks and compute 324 Big-LaMa backgrounds, one per task and selection. Each background is shared across rules. All 2,527 completed renders reproduce the geometric scale and mask IoU of the first pass. The other 65 attempts abstain. No output changes any pixel outside the union of the removal mask and nonzero warped opacity.

An editor with an oversized selection can satisfy that locality check while altering unrelated content. We therefore define two regions independent of the predicted mask. Let $S$ and $T$ denote the annotated visible source and destination masks. On $B=\overline{S\cup T}$, we compare the edit with the source photograph. On $V=S\setminus T$, we compare with the destination photograph, which shows what the object uncovered. The unchanged image is a control for both tests.

For a region $R$ with $N_R$ pixels pooled across tasks, let $E_R$ be the sum of squared errors over all three color channels. With 8-bit images we report

$$\mathrm{PSNR}_R=10\log_{10}\left(255^2\,3N_R/E_R\right). \qquad (4)$$

Pooling gives larger regions more weight. We also report the percentage of background pixels with a change in any channel. This measure is sensitive to changes as small as one intensity level.

**Table 3. Pixel preservation and recovery.** Higher PSNR is better. Lower background change is better. The unchanged control has zero background error by definition.

| Selection and rule | Background PSNR (dB) | Background changed | Vacated PSNR (dB) |
|:-------------------------|---------------:|----------------:|--------------:|
| Unchanged | $\infty$ | 0.00% | 10.66 |
| Annotated, fixed | 25.70 | 3.86% | 13.65 |
| Annotated, two cues | 26.04 | 3.76% | 13.68 |
| MobileSAM, fixed | 21.91 | 8.44% | 11.63 |
| MobileSAM, two cues | 21.77 | 8.70% | 11.59 |

Calibration improves annotated background PSNR by 0.34 dB and lowers click-based background PSNR by 0.14 dB relative to fixed size. The differences in vacated-region PSNR are below 0.05 dB for either selection. With point selection, 68 of 162 calibrated edits leave more than 10% of the original annotated object outside both the removal mask and the relocated layer. Those pixels are copied exactly. This is one way for a tightly localized renderer to leave a visible remnant at the source.

A camera shift, exposure change or cast shadow can affect $V$ even under perfect object removal. A misplaced foreground object can cover it again. The recovery score measures the final composite under these conditions and cannot isolate the quality of Big-LaMa.

\newpage

### 4.7 How much does the source selection matter?

Changing the estimator leaves the selected pixels fixed. Changing the selection alters the cutout, the source depth sample and the inpainting mask together. We replayed all 162 point prompts and verified exact agreement with the original masks. From each MobileSAM image embedding we then decoded three additional masks. We used the tight visible source box or expanded each side by 10% or 25% of its corresponding dimension, rounding to whole pixels and clipping at image boundaries. We kept the destination and fitted coefficients fixed. The estimator sees the predicted mask. It receives neither the box dimensions as a separate input nor a requested output size.

**Table 4. Effect of the source prompt on two-cue placement.** The second column counts moves given a box. IoU measures the selection against the source annotation. Errors are percentages. The final column counts moves where over 10% of the original object lies outside both edited regions. All rows contain 162 moves.

| Prompt | Boxes | IoU | Mean | Median | Hits | Remnants |
|:---------------------|------:|------:|------:|------:|-----:|--------:|
| Point | 0 | .597 | 61.22 | 29.29 | 35 | 68 |
| Tight box | 162 | .787 | 29.05 | 17.37 | 58 | 29 |
| Box + 10% | 162 | .731 | 35.00 | 19.99 | 47 | 34 |
| Box + 25% | 162 | .553 | 48.68 | 30.26 | 31 | 57 |
| Score below .80 | 5 | .606 | 57.54 | 27.32 | 36 | 66 |
| Lower quartile | 40 | .670 | 50.14 | 22.72 | 42 | 57 |

With 10% padding, width error falls by 26.22 points (95% pair bootstrap interval 6.41 to 49.40). At 25% padding, the mean remains below the point baseline but the median rises and the hit count falls. The tight box supplies accurate source extent by construction. These simulated prompts cannot establish the accuracy or cost of a user-drawn box.

**Can a score identify which edits need correction?** We tested replacing the point with the 10% box when MobileSAM's predicted mask quality fell below .80. Only five moves triggered this rule. We then explored a threshold at the 25th percentile of scores in the other four folds. This flagged 40 moves and reduced mean error by 11.08 points relative to point selection. We assumed every requested correction was completed.

A uniformly random set of 40 corrections would yield an expected mean error of 54.74%. The quartile policy improves on that expectation by 4.61 points, with a 95% paired interval from −3.94 to 13.82. This interval holds the correction fraction fixed. The evidence does not establish that the score reliably allocates a limited correction budget. The editor therefore makes correction available after every point edit.

\newpage

### 4.8 When a box helps and when it hurts

![Calibrated placements using a point or a 10% padded source box. The first two columns outline the predicted selections. The next two show RGB renders with pre-clipping width errors. The last column shows the photographed destination. Rows are the nearest ranks to the 10th, 50th and 90th percentiles of box error minus point error, in ascending order. ReS images [4, 13].](prompt_examples.jpg){width=100%}

The first click selects a region only 6 pixels wide despite a mask score of .939. The box recovers 82 of the annotated 84 pixels in width. In the last row, source IoU improves from .792 to .927, yet width error rises. Both estimates enlarge an object that should shrink. The smaller point selection partially compensates for the scale error.

Of the 162 requests, 86 have lower width error with the padded box, 45 have higher error and 31 tie. For the 58 enlargement cases that motivated this study, the mean falls from 53.31% to 25.06% (reduction 28.26 points, exploratory 95% interval 8.73 to 54.98). In this subset 31 improve, 11 worsen and 16 tie. The same destination can lead to different projected sizes because changing the selection moves the source anchor.

**Separating prompt effects from scale prediction.** With the 10% box, fixed size yields 44.72% mean error. Cursor depth with fallback yields 34.24%, depth-only calibration 35.21% and the two-cue model 35.00%. With this additional source information, depth-only calibration still has the most hits (58). Improving the prompt helps multiple methods.

**Full-color checks.** We rendered the 162 padded-box moves with Big-LaMa and the two-cue model. The background change rate falls from 8.70% to 6.62% and background PSNR rises from 21.77 to 22.62 dB. PSNR on the vacated region rises from 11.59 to 12.32 dB. The quartile policy selects between the two sets of renders and yields 22.56 and 11.89 dB, respectively. The other box sizes were scored on geometry only.

\newpage

## 5 Discussion

### 5.1 The cost of changing size unnecessarily

**Table 5. Post hoc breakdown by annotated destination-to-source width ratio.** The strata use recorded target widths and therefore cannot serve as an online selection rule. Values are mean percentage width errors with annotated source masks.

| Observed change | Moves | Fixed size | Two-cue fit |
|:---|---:|---:|---:|
| Growth above 10% | 58 | 27.35 | 22.52 |
| Within 10% of source | 30 | 5.42 | 13.09 |
| Shrinkage above 10% | 74 | 66.42 | 43.73 |

The basketball example concerns enlargement. In that subset the mean reduction is 4.84 points with supplied masks (95% pair bootstrap interval 0.11 to 9.21). For MobileSAM it is 8.45 points (−1.62 to 17.94). These exploratory intervals have no adjustment for multiple comparisons. The largest reduction, 22.69 points, occurs for shrinking objects. Percentage error penalizes oversizing small targets heavily. For moves where the original width is already close, automatic scaling more than doubles the mean error. A future decision rule could offer a fixed-size preview when a size change is uncertain. Testing that rule requires an independent split.

### 5.2 What prior benchmarks establish

PixelMan [2, Table 4] reports object and background PSNR of 35.90 and 27.18 dB at 16 inference steps on ReS. We use the same task identifiers with a new endpoint convention and different evaluation regions. Our geometric metrics draw on GeoDiffuser’s emphasis on adherence and PhyEdit’s box and mask comparisons. PhyEdit's ManipEval Table 1 reports normalized mask IoU scores of 20.10 for GeoDiffuser, 11.49 for PixelMan and 27.20 for PhyEdit. Their evaluator localizes the generated object with a vision-language model and SAM 3. Our renderer directly exposes opacity and our target is ReS. We therefore interpret their scores only within their benchmark. We did not run the three generative editors on our endpoint protocol.

A renderer can preserve a source texture while changing the object's physical pose incorrectly. Conversely, a generative edit can improve perceived depth while changing a logo. We check both geometric adherence and pixel preservation. Neither establishes scene realism, recovery of hidden texture or human preference.

### 5.3 Limitations

The target bottom center depends on the destination silhouette. Its vertical coordinate can encode part of the object's size even when it is a poor proxy for physical contact. Camera tilt, object rotation and truncation violate the simple model. The dataset lacks measured axial distances, support identities and independent gestures. Synthetic ambiguity checks cannot replace human evidence. The estimator requires a nonempty mask and valid depth. All tested directions met those conditions. At other resolutions the patch covers a different fraction of the scene. Runtime on Apple Silicon remains unmeasured.

\newpage

## 6 Conclusion

For the same 162 requested moves, a depth-informed resize reduces mean apparent-width error relative to fixed size. The two-feature calibration and the simpler cursor rule with fallback remain close. Depth-only calibration yields the most estimates within 10% of the observed width. Selection errors also limit source removal. In 68 click-based edits, over a tenth of the original annotated object remains outside both edit regions. A simulated box with 10% padding halves this remnant count. Larger boxes can lose the benefit, and the segmentation score alone gives uncertain guidance about when to request a correction. The next test should collect independent user gestures, correction time and physical movement without deriving the endpoint from the destination silhouette.

## Reproducibility and data availability

The [implementation and per-move measurements](https://github.com/vivekkumar1201/Auto-Image-Edit/tree/fdb0412ce98ea39d6b321eb53361654e9ee904e1/experiments/scale) include all five training splits, the visible-only sensitivity run, matched contrasts, prompt comparisons and perturbation tests. The local editor uses $(a,b)=(0.5722,0.5430)$ fitted after cross-validation on all pairs. The frozen checkpoint hashes are recorded in the model loader. No relocation-specific neural weights were fine-tuned. ReS data are available through the authors and the release in [13] for research use. No new human subjects were recruited.

## References

[1] R. Sajnani, J. Vanbaar, J. Min, K. Katyal and S. Sridhar. [GeoDiffuser: Geometry-Based Image Editing with Diffusion Models](https://arxiv.org/abs/2404.14403v2). WACV, 2025.

[2] L. Jiang et al. [PixelMan: Consistent Object Editing with Diffusion Models via Pixel Manipulation and Generation](https://arxiv.org/abs/2412.14283v2). AAAI, 2025.

[3] R. Xu, D. Zhou, X. Shen, F. Ma and Y. Yang. [PhyEdit: Towards Real-World Object Manipulation via Physically-Grounded Image Editing](https://arxiv.org/abs/2604.07230v3). ACM Multimedia, 2026. DOI 10.1145/3767308.3835046.

[4] Y. Wang et al. [Repositioning the Subject within Image](https://arxiv.org/abs/2401.16861). arXiv:2401.16861, 2024. [Dataset documentation](https://github.com/Yikai-Wang/SEELE-ReS).

[5] H. Zhou, X. Zuo, R. Ma and L. Cheng. [BOOTPLACE: Bootstrapped Object Placement with Detection Transformers](https://github.com/RyanHangZhou/BOOTPLACE). CVPR, 2025, pp. 19294–19303.

[6] L. Niu et al. [Making Images Real Again: A Comprehensive Survey on Deep Image Composition](https://arxiv.org/abs/2106.14490). arXiv:2106.14490, 2021.

[7] K. Pandey et al. [Diffusion Handles: Enabling 3D Edits for Diffusion Models by Lifting Activations to 3D](https://arxiv.org/abs/2312.02190). CVPR, 2024.

[8] D. Winter et al. [ObjectDrop: Bootstrapping Counterfactuals for Photorealistic Object Removal and Insertion](https://arxiv.org/abs/2403.18818). ECCV, 2024.

[9] C. Zhang et al. [Faster Segment Anything: Towards Lightweight SAM for Mobile Applications](https://arxiv.org/abs/2306.14289). arXiv:2306.14289, 2023.

[10] L. Yang et al. [Depth Anything V2](https://arxiv.org/abs/2406.09414). NeurIPS, 2024.

[11] R. Suvorov et al. [Resolution-Robust Large Mask Inpainting with Fourier Convolutions](https://arxiv.org/abs/2109.07161). WACV, 2022.

[12] Torchvision contributors. [Gallery example, dog1.jpg](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/gallery/assets/dog1.jpg). Torchvision repository.

[13] L. Jiang et al. [PixelMan ReS task manifest and annotations](https://github.com/LiyaoJiang1998/PixelMan/tree/a901a2e64c0de2b4b23e92323d19e6bca278e730/datasets/ReS). Release revision a901a2e.

[14] Z. Zheng et al. [Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression](https://arxiv.org/abs/1911.08287). AAAI, 2020.

[15] J.-F. Lalonde et al. Photo Clip Art. ACM Transactions on Graphics, 26(3), 2007.

[16] G. Koo et al. [FlowDrag: 3D-aware Drag-based Image Editing with Mesh-guided Deformation Vector Flow Fields](https://arxiv.org/abs/2507.08285). arXiv:2507.08285, 2025.
