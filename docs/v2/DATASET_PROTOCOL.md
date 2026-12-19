# Controlled capture protocol for confirmatory evaluation (design; not yet collected)

Status: **design only. No images have been captured.** The size comes from the Phase 5 power analysis
(`PHASE5_RESULTS.md` §7).

## 1. Purpose

ReS (162 moves) was used for development and is underpowered. This dataset is for **confirmatory** testing of the
frozen Phase 5 analysis plan, with:

* measured (not annotated) object positions;
* known enlargement factors from 1.1× to 4×;
* support surfaces that are controlled.

## 2. Size

| Target | Moves | Basis |
|---|---|---|
| Minimum (detect Δ = 0.02 overall) | 600 | power analysis: n ≈ 570 with design effect 1.43 |
| Planned (detect Δ = 0.01; strata ≥ 300) | 2,400 | n ≈ 2,300 |
| Stretch | 5,000 | brief §9 |

Capture is organised in **scenes**. A scene is one camera pose with 6–10 object positions, giving 30–90 directed
moves per scene. Clustering is by scene, so the design effect has to be re-estimated after a 10-scene pilot. If it
is above 2, add more scenes rather than more moves per scene.

## 3. Factors (balanced across scenes)

| Factor | Levels |
|---|---|
| Object | basketball (rigid, known diameter 24 cm), 1 L bottle, cardboard box, chair, 4 household objects |
| Scene | indoor (≥ 50 % of scenes), outdoor |
| Support | ground-plane only; elevated only (table); ground ↔ elevated crossings |
| Enlargement | bins 1.0–1.1, 1.1–1.5, 1.5–2, 2–3, 3–4 (and the reverse moves), each ≥ 15 % of moves |
| Occlusion | none; a controlled occluder covering 20–50 % of the destination |
| Focal length | phone main lens (~26 mm equivalent), ultra-wide, telephoto |
| Truncation | ≥ 10 % of positions with the object touching the image border |

## 4. Capture procedure (per scene)

1. Fix the camera on a tripod. Record the device, lens, resolution and EXIF focal length. Take one photo of a
   checkerboard for intrinsics; it is used only for analysis, never as an inference input.
2. Mark the object positions on the support surfaces with tape. Measure each position from a scene origin with a
   laser distance meter (±2 mm), along two axes plus height. For the camera, record its height and the distance to
   the origin.
3. For each position, photograph the object alone. Keep the lighting fixed: no flash, exposure locked.
4. Photograph the empty scene once, as the background reference for the restoration metrics.
5. Annotate, for each photo:
   * the visible mask (polygon tool);
   * the amodal mask, where an occluder is present;
   * the contact point.

## 5. Ground truth derived

* Apparent scale label y = log(w_dst/w_src), where w is the width of the amodal mask (as in ReS).
* The measured 3D positions give the physical translation vector and the true depth ratio Z_s/Z_t. This is reported
  **separately** from the apparent-scale label (rule: apparent scale ≠ 3D translation).
* PSNR/SSIM/LPIPS use the photographed object-at-destination image as the reference.

## 6. Inference inputs (deployed setting)

The inputs are one RGB photo, the object selection (click or mask), and the destination point. Measured positions,
intrinsics and the empty plate are never inference inputs.

## 7. Splits

* Scenes are split 60/20/20 into train / validation / test, stratified by scene type and support.
* The test split stays sealed until the analysis plan (PREREGISTRATION.md, with any amendments) is frozen and
  committed.

## 8. Other data sources (to be investigated, not yet verified)

* Public real-image datasets with object relocations or measured geometry are needed. None has yet been read and
  checked for this purpose, so none is named here. This is part of the outstanding literature work.
* Synthetic rendered scenes (a physically based renderer with known geometry) can give controlled geometric
  experiments. Their results must be reported separately and never as real-world validation.

## 9. Ethics and logistics

* Photograph only objects and spaces the team owns or has permission to use. No people should appear in frames.
* Effort estimate: about 20 minutes per scene for capture and about 30 minutes for annotation. 2,400 moves ≈ 50
  scenes ≈ 40 hours.
