# How accurately does a drag predict object size?

**Result.** Depth-based resizing lowered average width error relative to a fixed-size move on matched cases. Reading depth at the drop pixel yielded lower mean error than the studio support check in both automatic-acceptance subsets. With the supplied mask, those errors were 30.6% and 32.4% over the same 140 moves. With MobileSAM, they were 42.3% and 45.1% over the same 130 moves. The evidence supports a depth baseline. It does not establish an accuracy advantage for the current support check.

## Paired photographic benchmark

We evaluated all 162 directed moves listed in the PixelMan release of ReS, representing 100 pairs of photographs. Forward and reverse moves share photographs. Each target photograph provides an observed object silhouette. ReS has no measured axial distances, verified intended support labels, or independent user reference taps. Some subjects also change apparent orientation, pose or visibility. These results describe apparent width on this set.

### Using a supplied object mask

This run isolates placement using the dataset's source mask. Width error and IoU are averaged over completed edits. The within-10% count uses every attempted move as the denominator.

| Placement rule | Completed | Reference requested | Mean width error | Median width error | Within 10% / all attempts | Mean visible mask IoU |
|---|---:|---:|---:|---:|---:|---:|
| Fixed size | 162/162 | 0 | 45.1% | 27.2% | 31/162 | 0.433 |
| Depth at drop pixel | 161/162 | 0 | 32.5% | 17.7% | 44/162 | 0.505 |
| Automatic support check | 140/162 | 21 | 32.4% | 18.2% | 41/162 | 0.516 |
| Support check + one scripted tap | 153/162 | 21 | 33.9% | 19.4% | 43/162 | 0.510 |

### Using MobileSAM from a simulated source click

The click is the pixel furthest from the boundary inside the source annotation, selected by Euclidean distance transform. The predicted mask is shared by every policy in the second run. Both runs use the same destination gesture and depth model. On 71 of 162 available predicted masks, MobileSAM's source bounding-box width differed from the annotated source width by more than 25%. This describes source selection before any scale is applied.

| Placement rule | Completed | Reference requested | Mean width error | Median width error | Within 10% / all attempts | Mean visible mask IoU |
|---|---:|---:|---:|---:|---:|---:|
| Fixed size | 162/162 | 0 | 74.0% | 32.0% | 31/162 | 0.373 |
| Depth at drop pixel | 158/162 | 0 | 53.6% | 28.7% | 32/162 | 0.407 |
| Automatic support check | 130/162 | 28 | 45.1% | 27.1% | 29/162 | 0.433 |
| Support check + one scripted tap | 145/162 | 28 | 48.8% | 27.1% | 32/162 | 0.421 |

### Equal-case comparisons

Support checks can abstain, which changes the composition of the completed set. The following mean width errors compare the methods on common tasks.

Supplied mask:

| Cases with a completed edit | Number | Fixed size | Cursor depth | Support check |
|---|---:|---:|---:|---:|
| Automatic support check | 140 | 46.2% | 30.6% | 32.4% |
| Support check + one scripted tap | 153 | 45.9% | 31.9% | 33.9% |

MobileSAM:

| Cases with a completed edit | Number | Fixed size | Cursor depth | Support check |
|---|---:|---:|---:|---:|
| Automatic support check | 130 | 47.7% | 42.3% | 45.1% |
| Support check + one scripted tap | 145 | 50.7% | 44.5% | 48.8% |

### How to read the measurements

* The working photo has a 384-pixel long edge. The outdoor Depth Anything V2 metric model, the studio default, is fixed across mixed indoor and outdoor scenes. The destination is the bottom-center of the target's visible bounding box. Only that point is used to control the edit. The rest of the target annotation is reserved for scoring.
* Fixed size preserves the source width. The cursor rule reads a single destination pixel and uses the same source-depth estimator as the support check. Fixed size uses the cursor depth for visibility only. The support policy uses the deployed sampler and plane checks. On rejection the additional automated policy tries one predetermined point three sampling radii sideways and two radii down, clipped to the frame. Its cue has no access to target depth or target mask extent. An unresolved cue or invalid source geometry stays in the denominator. Requests count simulated events, not human effort.
* Width error is 100 × |scaled source bounding-box width / observed target width − 1|, evaluated before clipping and occlusion. Visible IoU compares the final visible alpha above 0.5 to the target annotation. Visible contact error measures displacement of the bottom-center of the rendered visible bounds from the annotated target bottom-center. It can expose clipping, masking or occlusion. The requested anchor was supplied by construction, so this is not independent physical-contact localization.
* Mean visible contact errors with supplied masks were Fixed size: 2.6 px (162 nonempty); Depth at drop pixel: 2.5 px (161 nonempty); Automatic support check: 3.1 px (140 nonempty); Support check + one scripted tap: 2.9 px (153 nonempty). With MobileSAM they were Fixed size: 2.9 px (162 nonempty); Depth at drop pixel: 1.0 px (158 nonempty); Automatic support check: 1.4 px (130 nonempty); Support check + one scripted tap: 1.3 px (145 nonempty). Fully hidden or empty outputs have zero IoU and undefined visible contact. See the CSV status and the JSON nonempty counts.
* Big-LaMa constructs the source-removed plate once per source mask. The same plate, source depth map, placement renderer and occlusion threshold are shared by policies. Shadows are off. The four saved example panels are the first four entries in the task list. A black result panel denotes an unresolved edit. IoU and width concern the object, not inpainting quality. Logs, per-direction values and example composites accompany this report.

![Mean width error on common automatically accepted moves.](matched-errors.png)

## Controlled experiments with known answers

Twenty ordered disk moves used known depths and an independently rendered target disk. Fixed size gave 80.21% mean diameter error, IoU 0.308, local PSNR 15.49 dB and SSIM 0.764. Supplied geometry gave 0.73%, 0.971, 31.99 dB and 0.973. With a calibrated horizon the mean error was 0.73%. Moving the horizon by +10 or −10 pixels gave 11.88% or 2.50%. These are synthetic projection controls.

Five deliberately constructed depth maps exercised clear floor, competing supports and occlusion. Two fixtures have the same input and drop point but different intended surfaces. A single cursor pixel selected the wrong surface in 2/5. The automatic support check accepted 2/5, with one wrong automatic edit. Scripted correct reference taps resolved the other three, yielding 4/5 correct and 3/5 requested taps. The wide obstruction remained wrong, doubling width. Supplied ground-truth depths yielded the intended geometric width in all five fixtures. The reference on these synthetic cases knows the surface label. The ReS scripted cue does not. These counts do not estimate a field error rate.

## Scope and missing measurements

The measured-depth control for real photographs requires paired object distances. Real wrong-surface rates and the benefit of a human reference tap require independently recorded intentions and taps. All three are unavailable for this release. Seven geometry and support tests passed, and two independent gallery images completed the full studio API pipeline. The reported edits and measurements are for Relocation Studio. No third-party paper scores are included as replications.

## Reproduction

Source dataset: [ReS](https://github.com/Yikai-Wang/ReS), using the [PixelMan release](https://github.com/LiyaoJiang1998/PixelMan/tree/a901a2e64c0de2b4b23e92323d19e6bca278e730/datasets/ReS). The fetch script verifies every file against that revision. From the studio repository root in its model environment:

```sh
python experiments/placement/fetch_res.py res-data
PYTHONPATH=. python experiments/placement/run.py res-data run
PYTHONPATH=. python experiments/placement/run.py res-data run/point-prompt --point-prompt
python experiments/placement/summarize.py run
python experiments/placement/summarize.py run/point-prompt
```

Additional stratified and matched tables are generated with `python experiments/placement/compare.py run`.

Set RELOCATION_MODELS to the local checkpoint directory when using a non-default cache. Each run writes one row per task and policy. The known-depth condition is explicitly unavailable for every ReS task.
