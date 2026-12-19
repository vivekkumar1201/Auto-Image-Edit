# Automatic scale during object relocation

This is the original design survey. See the [current manuscript](paper/journal/manuscript.pdf), [experimental evidence](paper/journal/README.md) and [earlier studies](paper/README.md) for subsequent implementations and results.

## Research question

Can a phone infer the intended support surface from one drag, keep an object's physical size plausible throughout the gesture, and reduce corrective pinches? Start with a stationary basketball on a court. A foreground/background label gives order, but two objects both labeled background may be at 5 m and 30 m. Preserve continuous geometry alongside instance masks.

## Prior work and practical implications

This targeted survey uses public project repositories and documentation through 2026. Direct arXiv access was blocked. Device behavior, patents, independent benchmark results and publication priority remain unverified. Treat the reported Samsung behavior as a baseline to reproduce on a named device and software build. A plausible generative result alone cannot reveal how the model computed size.

| Work | What it contributes | What the editor must still decide |
|---|---|---|
| [Adobe Vanishing Point](https://helpx.adobe.com/photoshop/using/vanishing-point.html) | Established product precedent for perspective-aware placement on a defined plane | Infer support automatically and distinguish upright objects from textures pasted onto the plane |
| [DragGAN, 2023](https://github.com/XingangPan/DragGAN) and [DragDiffusion, 2024](https://github.com/Yujun-Shi/DragDiffusion) | Point-driven feature manipulation | A handle endpoint alone leaves physical distance ambiguous |
| [Diffusion Handles, CVPR 2024](https://github.com/adobe-research/DiffusionHandles) | Lift diffusion features with depth, transform in 3D, regenerate | Supply the transform from the drag. Useful offline comparator |
| [Image Sculpting, CVPR 2024](https://github.com/vision-x-nyu/image-sculpting) | Explicit 3D geometry control for object edits | Reconstructing invisible surfaces introduces uncertainty. Test for large viewpoint shifts |
| [GeoDiffuser, WACV 2025](https://github.com/RahulSajnani/GeoDiffuser) | Geometry-guided diffusion for spatial edits | Compare preservation of logos and unchanged scene areas against simple resampling |
| [FlowDrag, ICML 2025](https://github.com/kookie12/FlowDrag) | Mesh deformation guides a dense flow field | Distinguish intentional deformation from rigid relocation |
| [3DRAG, ACM MM 2026 per authors](https://github.com/L-avenir/3DRAG) | 3D-native object dragging and a benchmark, with GLB output | Related 3D manipulation research. Its output task differs from editing one RGB photo |

The scale law and plane-aware interaction have precedents. A testable contribution is whether automatic support selection with uncertainty handling reduces manual intervention on mobile while preserving object appearance.

## Geometry and interaction

Use the bottom contact point as the anchor. Retain the finger-to-anchor offset when starting a drag. In a fixed pinhole camera, a small front-facing object of width W projects to w ≈ fx W / Z. Thus the width and height multiplier is Z_source / Z_target, where Z is optical-axis depth. A 48 px ball at 8 m becomes 128 px at 3 m. Moving laterally at equal Z leaves it 48 px wide. Always sample the original pixels.

For a level camera at height H over a flat floor, v − horizon = fy H / Z. Divide target by source offsets from the horizon to obtain the multiplier. The demo uses this approximation. Scale becomes unstable near the horizon. For tilted cameras, undistort first and intersect each ray r = inverse(K) [u,v,1] with the fitted support plane n·P + d = 0. Then P = −d r / (n·r) and the translation is P_target − P_source. Reject near-parallel rays and intersections behind the camera. Apply that translation to lifted object points and reproject with a z-buffer for large or deep objects. A sphere's center sits a radius above its support, so contact depth is an approximation when tilted.

A common multiplicative depth factor cancels. Unknown additive shifts do not. Pure inverse depth requires the reversed ratio. Never divide two values from a min-max normalized visualization. Convert radial range to axial Z before using it. A floating ball has no contact constraint. Offer a depth slider or tap-to-match reference in that case.

## Proposed implementation

1. On selection, cache an RGB-aligned depth map, intrinsics, confidence and a soft instance matte. Try [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) with tap and corrective points. Refine the boundary separately and isolate cast shadows. Flag partial objects for completion.
2. Benchmark [Depth Anything V2 Metric Small](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth) with appropriate indoor/outdoor weights against [Depth Pro](https://github.com/apple/ml-depth-pro) and [DA3Metric-Large](https://github.com/ByteDance-Seed/Depth-Anything-3). Verify focal normalization, export compatibility, weight licenses and device latency before selection. Use calibrated capture depth when available.
3. Exclude the selected object and sample floor pixels around its base. Robustly fit local planes in 3D. At the destination, score surface continuity, fit residual, semantic class and proximity. Avoid sampling a defender's leg as the court. Keep the current surface until another wins consistently. If ambiguous, freeze the last reliable scale and offer a surface choice.
4. On drag, update only the contact intersection, scale and alpha composite. Smooth log scale, show exact final placement on release, and allow a pinch override. Compare object depth against retained scene depth per pixel so nearer objects occlude it. Replace stale source depth with inferred support depth where appropriate.
5. Prepare a clean background once per selection. Remove the original and its shadow with a slightly expanded mask, protecting nearby foreground. Benchmark [LaMa](https://github.com/advimman/lama) against a generative fill and test continuity of court lines. Composite after fill even for overlapping moves. On release synthesize the contact shadow and match sharpness, noise and local color. Restrict generative refinement to missing regions and seams. Inspect logos after large enlargement.

## Source reuse audit

The local Auto-Image-Edit checkout had no commits. The public [wallpaper app](https://github.com/vivekkumar1201/Dynamic-Wallpaper-Resize) has an ImageUploader and App.tsx file handling suitable for a React port. Its [Gemini wrapper](https://github.com/vivekkumar1201/Dynamic-Wallpaper-Resize/blob/HEAD/services/geminiService.ts) is a remote image/prompt/aspect-ratio path. It does not expose a calibrated depth map or constrained mask input. The public Focal-length-transformation-Dataset repository returned empty. The background recompression source remains unidentified. No code from those projects was imported.

When available, inspect the recompression project for raw depth before normalization, mask polarity and feathering, camera intrinsics after cropping, backward warps, hole masks, and mobile inference wrappers. Test alignment with a hard edge and depth ratios with known distances. Reuse its projection utilities if they support object-local transforms. Keep the camera and unselected scene fixed. A global background warp would move unrelated content.

## Validation plan

Lock the camera. Photograph a marked ball at 2, 3, 4, 6 and 8 m and several lateral positions. Capture a clean plate and repeat with an occluder, steps and a table. Measure reference pixel diameters and contact points directly. Hold out entire scenes. Compare fixed size, manual pinch, horizon, predicted plane, direct depth sampling and measured depth. Include reverse moves, equal-depth moves and ambiguous aerial targets.

Report median and 95th percentile absolute percentage width error, contact error normalized by ball diameter, occlusion-mask IoU, unchanged-region differences, correction gestures, completion time and failure rate. Separate geometry errors from inpainting quality by testing on clean plates first. Measure cold selection time, warm drag frame time, peak memory, energy and final fill time on the named phone. A 60 Hz display gives 16.7 ms per frame. This is a design budget, not a measured result.
