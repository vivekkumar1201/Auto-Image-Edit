---
title: "Perspective-Consistent Scaling for Single-Image Object Relocation"
subtitle: "A training-free baseline and a controlled study of horizon error"
geometry: margin=0.94in
fontsize: 11pt
colorlinks: true
---

## Abstract

Dragging a selected object across a photograph specifies where to put it in the image. Its appropriate size depends on where the user intends it to sit in the scene. We study the constrained case of a rigid object resting on a visible support surface in a fixed-camera image. Our editor anchors the cutout at its base, estimates a scale factor from two support depths or a supplied horizon, fills the source region, and composites the resized object at the destination. The method requires no training. On 20 ordered moves of a synthetic disk between five depths, the mean absolute percentage error in rendered diameter was 0.73% with known geometry and 80.21% for a fixed-size translation. Moving the assumed horizon down by ten pixels in a 240-pixel-high image increased the mean error to 11.88%. The experiment isolates projection and rasterization under ideal conditions. It motivates a paired photographic evaluation of support selection, placement accuracy and the number of manual corrections required during editing.

**Keywords** — computational photography, object relocation, perspective scaling, depth-aware compositing, ground-plane geometry

## 1. Introduction

Consider a basketball resting beyond the free-throw line. A user picks it up in a photograph and drags it to a point near the camera. Keeping its original diameter can make it look like a smaller ball. A pinch gesture can correct the discrepancy, but asks the user to estimate a quantity already constrained by the scene. If the same ball moves sideways at constant depth, its diameter should stay nearly constant. A useful editor must accommodate both gestures.

The earlier background-reprojection manuscript [1] investigates a related photographic effect. It preserves a foreground subject while changing the apparent compression of a background. In the present task the camera is fixed, the subject of the edit moves, and stationary objects supply reference geometry. This changes both the spatial extent of the warp and the appropriate ground truth. A telephoto view of the scene answers a different question from a second photograph of the ball at its destination.

We contribute an executable reference pipeline, an experiment that measures the rendered object boundary, and a sensitivity analysis for a user-supplied horizon. The scientific question is how much of a placement error can be attributed to scene interpretation once the projection rule itself is known. This distinction matters for deciding whether to improve the depth estimator, the contact-point detector, or the image synthesis stage.

## 2. Related work

Single-view metrology recovers spatial relationships by combining perspective constraints with reference geometry [2]. A floor contact supplies one such constraint. It restricts a target pixel, which otherwise defines an entire viewing ray, to the point at which the ray meets a support surface. Our implementation uses the level-camera, horizontal-plane case as a transparent baseline.

Point-based editors such as DragGAN [3] use handles to move features through a generator. Diffusion Handles [4] lifts image features into 3D and conditions synthesis on a transformed representation. These approaches support changes in appearance beyond what a single cutout can express. Our narrower problem makes it possible to measure whether the size is correct even when texture generation is absent.

The predecessor manuscript [1] combines alpha matting, monocular depth, multiplane compositing and parameter optimization. On its 100 Wide2Long test pairs it reports SSIM of 0.5501 for the full method and 0.6358 for a 1.1× crop. Removing depth-dependent plane scaling improved its reconstruction metrics. Those findings motivate evaluating a local object transform independently. The reported Wide2Long metrics belong to the earlier study. Here, a localized diameter error is directly interpretable and remains sensitive when the edited object occupies few image pixels.

## 3. Method

### 3.1 Selection and contact

The input consists of an upright RGB image, a selected instance, a destination pixel and either an aligned axial-depth map or a horizon row. The Python implementation accepts a grayscale object mask or estimates a binary mask with GrabCut initialized by a user rectangle [5]. The midpoint of the lowest bounding-box row approximates the contact point. This convention is reproducible for a ball and can fail for a chair with separated feet, an occluded base or a cast shadow included in the mask.

### 3.2 From depth to image size

Let an object of width $W$ lie approximately parallel to the image plane at camera-axis depth $Z$. For focal length $f_x$ in pixels, its projected width is $w=f_x W/Z$. With source and destination depths $Z_s$ and $Z_t$, the scale is

$$s = \frac{w_t}{w_s}=\frac{Z_s}{Z_t}.$$

For source contact $a_s$, target contact $a_t$ and object pixel $p$, the new pixel location is $p'=a_t+s(p-a_s)$. This similarity transform places the base exactly at the requested point. At 8 m, a ball 48 pixels wide should occupy approximately 96 pixels at 4 m. A common multiplicative scale in both depth measurements cancels. An additive depth offset biases the ratio.

For a level camera at height $H$ above a horizontal floor, with image rows increasing downwards, a floor point at row $v$ obeys $v-h=f_y H/Z$, where $h$ is the horizon row. Consequently,

$$s = \frac{v_t-h}{v_s-h}.$$

Both contacts must lie below the horizon. A source near the horizon makes the denominator small, so a few pixels of horizon or contact error can materially change the inferred scale.

### 3.3 Visibility and image completion

In depth mode the editor takes the median valid depth in a patch up to seven pixels wide and four pixels high directly below each contact. It excludes the selected object and rejects a patch with fewer than four valid values or a 90th-to-10th percentile depth ratio above 1.25. These thresholds are implementation choices awaiting calibration. The editor fills the vacated mask with Telea inpainting [6], warps premultiplied color and alpha, and composites them onto the filled image. In depth mode, visible scene pixels more than 5% nearer than the target depth occlude the relocated cutout. One depth represents the whole object.

The Python pipeline produces a completed move. A separate browser prototype supports continuous dragging, a fixed-size comparison and polygon selection. In photo mode that prototype leaves the source visible for side-by-side inspection. Automatic depth inference, learned inpainting and shadow reconstruction remain research extensions.

![A synthetic disk moved from 8 m to 4 m. Each panel is an equally sized crop centered horizontally on the disk. The dots mark the true horizon. The correct target diameter is twice the source diameter.](relocation.png){width=93%}

## 4. Experimental design

We generated a 480 × 240 image with a uniform background and an opaque colored disk. Five nominal axial depths, 2, 3, 4, 6 and 8 m, determine the ground-contact row $24+384/Z$ and disk radius $48/Z$ in pixels. All five radii and contact rows are integers. We evaluated every ordered pair of distinct depths, producing ten approaching and ten receding moves. The source and target have different horizontal coordinates and ample room inside the frame. The benchmark supplies the exact mask, so segmentation errors do not enter the width measurement.

We compared fixed-size translation, exact support depth, the true horizon at row 24, and horizon estimates at rows 34 and 14. For depth mode the fixture assigns the source depth on the left and target depth on the right. This tests the depth interface under known inputs. For each transformed image we threshold the red channel above 150 in the destination region and measure the span between its extreme occupied column centers. The target span is $96/Z_t$. The score is $100|w_{\mathrm{measured}}/w_{\mathrm{target}}-1|$. Fixed-size translation uses the known source span, which an integer translation preserves exactly. We report means and maxima over the complete grid. These deterministic moves share the same scene and object.

## 5. Results

**Table 1.** Error in rendered diameter for the same 20 synthetic moves per condition. Lower values indicate closer agreement with the target projection.

| Size or geometry condition | Mean error (%) | Maximum error (%) |
|:---------------------------|---------------:|------------------:|
| Fixed source diameter | 80.21 | 300.00 |
| Supplied exact support depths | 0.73 | 6.25 |
| Supplied exact horizon | 0.73 | 6.25 |
| Horizon 10 pixels lower | 11.88 | 25.00 |
| Horizon 10 pixels higher | 2.50 | 8.33 |

The two exact-geometry modes give the same scale by construction. Their measured width can still differ from the reference because interpolation followed by thresholding measures a rasterized edge. At the smallest target diameter of 12 pixels, a single pixel of span is already 8.33% of that diameter. The fixed-size maximum of 300% occurs when a disk that should shrink to one quarter of its source diameter keeps its original width. Relative error weights such overestimates more heavily than reciprocal underestimates. The mean therefore depends on the chosen distribution of moves.

An incorrect horizon changes the scale to $(v_t-h-\delta)/(v_s-h-\delta)$, where positive $\delta$ moves the horizon down the image. This perturbation shrinks the denominator most severely for distant sources. At 8 m the source stands 48 pixels below the true horizon. Moving the inferred horizon down ten pixels reduces that distance to 38. For a move to 2 m, the predicted scale becomes $182/38=4.79$ against a reference of 4. This explains why equal displacements of the horizon in opposite directions produced asymmetric errors.

Four additional implementation tests passed. They cover box-based segmentation and enlargement with source filling, preservation of a nearer occluder, a reverse move overlapping the original region, and rejection of invalid depth. These checks exercise distinct code paths. The color of a few synthetic pixels provides limited evidence about seam quality or removal of a real cast shadow.

## 6. Discussion and photographic evaluation

The engineering result is that a drag can control both position and scale without learning an object-size prior. The larger research problem is deciding which surface the user intended. Dropping a ball over a defender's shoe may mean placing it on the court behind the player. A depth sample on the shoe measures a real distance yet gives the wrong answer. A ball held in the air has no floor contact at all. These examples motivate estimating confidence in the support assignment and allowing the user to select a reference when the assignment is ambiguous.

A paired photographic experiment would place a marked ball at measured positions on a court with a locked camera, focal length and exposure. A clean plate would supply the source-removal reference. Add a second surface, a partially occluding object and an elevated ball to challenge the assumptions. Use independent locations for tuning and evaluation. Compare fixed size, manual resize, known contact depths, supplied horizon and estimated support depth with the same masks. Record diameter error, contact error normalized by reference diameter, and the fraction of attempted moves for which a method returns a placement. Report errors by direction, distance and scene. Use scene-level resampling for uncertainty estimates once enough independent scenes have been collected.

For an interaction study, counterbalance manual and automatic scaling on the same target placements and measure correction gestures and completion time. For appearance, evaluate the vacated area against the clean plate, score occlusion against labeled boundaries, and ask blinded raters to judge contact and shadows. Whole-image similarity alone can conceal a badly placed small object. Mobile claims require measured drag latency, final render time and peak memory on named hardware. The current study includes no human trials, real-photo accuracy measurements or on-device performance results.

## 7. Conclusion

For a supported object in a fixed-camera image, contact geometry determines a tractable resizing rule. A working editor and a controlled sensitivity study establish a reference against which learned components can be tested. The rise in mean error from 0.73% to 11.88% when the horizon moved down ten pixels identifies a concrete source of failure before introducing image synthesis. Paired captures across multiple surfaces can now determine how much accuracy is lost to contact estimation and whether users make fewer corrective gestures.

## Reproducibility

The implementation under study is commit `0e57930` of the [Auto-Image-Edit repository](https://github.com/vivekkumar1201/Auto-Image-Edit). With the repository dependencies installed, run `python benchmark_scale.py` to reproduce Table 1 and `python -m unittest -v` to run the four checks. The benchmark uses generated arrays and requires no downloads of images or model weights.

## References

1. *Alpha Guided Depth Aware Framework for Background Compression with Modified CoAtNet and Improved Walrus Optimization Algorithm*. Supplied research manuscript, sections 3–4.
2. A. Criminisi, I. Reid and A. Zisserman. Single View Metrology. *International Journal of Computer Vision*, 40, 123–148, 2000.
3. X. Pan et al. Drag Your GAN: Interactive Point-based Manipulation on the Generative Image Manifold. *ACM Transactions on Graphics*, 42(4), 2023.
4. K. Pandey et al. Diffusion Handles: Enabling 3D Edits for Diffusion Models by Lifting Activations to 3D. *CVPR*, 2024.
5. C. Rother, V. Kolmogorov and A. Blake. GrabCut: Interactive Foreground Extraction Using Iterated Graph Cuts. *ACM Transactions on Graphics*, 23(3), 309–314, 2004.
6. A. Telea. An Image Inpainting Technique Based on the Fast Marching Method. *Journal of Graphics Tools*, 9(1), 23–34, 2004.
