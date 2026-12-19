# Translation from one drop

[Architecture](../../docs/figures/translation.png) · [Vector artwork](../../docs/figures/translation.svg) · [Solver](../../translation.py) · [Example API results](results/example.json)

[Example stage images](example/) · [Subsequent two-candidate study](../../paper/journal/)

## Try the unit

In the studio choose **Translation · surface check** for a single drag, **Translation · toward camera** to supply a direction, or **Translation · same surface** if the contact should stay on its original plane. The previous default remains in place. After an edit choose **Projection** to inspect the path or **Download trajectory** to save the solver output. The overlay samples uniform 3D travel between the endpoints. It does not recover the actual physical path.

A call to the existing preview or place endpoint accepts `rule` values `trajectory`, `foreground` and `surface`, respectively. For example, on the prepared 500-pixel sample run
```json
{"target":[156,443],"rule":"foreground"}
```
The optional `intrinsics` argument is a 3 × 3 upper triangular pinhole matrix with positive focal lengths and last row [0,0,1], expressed at the working resolution. Only provide this matrix when known. The resulting `motion.cameraTranslation` uses the depth model's units, x right, y down and z away. With unknown intrinsics, `motion.axialFraction` is estimated ΔZ/Zs. The mask base is the bottom center of its bounding box. The solver models the destination as the new location of this base. It assumes axial depth and a stationary pinhole camera.

## Reproduction

Follow the [scale study](../scale/README.md) through source preparation and the optional box prompt cache. Set PYTHONPATH to the repository root. Use an empty output directory. The benchmark reads the prior fold fits from the checked-in scale results. Recreating the prompt cache or generating a new example needs the model checkpoints. The synthetic and photographic scoring uses cached source predictions, with no RGB inpainting during scoring.

```sh
export PYTHONPATH=.
python experiments/translation/benchmark.py ../res-data ../scale-cache ../translation-run --prompts ../prompt-cache
python experiments/translation/verify.py
python -m unittest -v
python check_studio.py
python experiments/translation/example.py ../translation-example
python experiments/translation/figure.py ../translation-example ../translation.svg
```

The verifier checks the release CSVs in this folder. Use Inkscape for SVG export to PNG and PDF. The plotting code embeds original RGB and model outputs from the example with a schematic of the two sampling strips. This example uses the deployment fit. The CSVs use held-out fits on ReS.

## How it works

1. Find the source base p and new base q. Compute median positive depth at either base in a 7 by 5 patch extending down from its row. Fit inverse axial depth as an affine function of image coordinates on each side of the p-to-q segment. The object mask is excluded from the plane fit.
2. The inner strips have 17 stations and a 6 by 5 grid at each. Take radius R = max(4, round(0.045 min(H,W))). The horizontal offsets have magnitudes 0.45R through 1.55R, and vertical offsets run from 0.15R through 1.35R below each station. Each fit uses six least squares iterations with Cauchy weights on relative inverse-depth residuals at scale 0.04. Require rank three, 40 valid samples, 12 per third, at least 70% in each third within 8% residual, positive predictions and agreement across strips within a factor of 1.12 at both endpoints. Repeated sample coordinates are weighted by visit count. The check is heuristic.
3. Combine accepted estimates with a geometric mean. The selective rule requires source agreement with the local patch within a factor of 1.12 and a plane destination more than 1.25 times the local depth. Otherwise use the earlier calibrated log scale. Same-surface mode removes the destination test and can retry the fit with an additional horizontal offset of 1.5R on both sides. If the fits fail it uses the raw local depth ratio. These assumptions are incompatible with some moves across tables or steps.
4. Foreground mode takes the selective estimate and computes the median of a normal log-scale model conditioned on growth. Its residual spread is proportional to the square root of normalized drag length. Only use this mode when the user intends approach. The fitted spread is stored in scale_weights.json. It is an empirical error model.
5. Turn the estimated scale into a depth ratio r = 1/scale. In camera coordinates the displacement is Zs K⁻¹(r q − p) using homogeneous endpoints. At time t, scale is 1/(1−t+tr). The projected anchor is ((1−t)p+trq)/(1−t+tr). The renderer uses a planar cutout at the final scale. The solver also supports a different relative depth per point through Motion.project. Dense object reconstruction and new surface synthesis are outside this implementation. Effective target depth for travel and observed depth for visibility are logged separately. A support override uses the fitted surface depth for visibility to preserve nearer occluders.

## Evidence

- [ReS summary](results/photos_summary.csv) and [rows](results/photos.csv). Width error, absolute log error, hits within 10%, rendered mask IoU and visible centroid displacement in 384-long-edge pixels. A supplied drop fixes the geometric anchor. Centroid displacement is independent of that constraint but affected by shape and occlusion. The plane_ok field describes the initial paired fit. The outer retry is identified by its mode in individual rows.
- [Direction summary](results/foreground_summary.csv), [rows](results/foreground.csv), [training fits](results/foreground_fits.json) and [paired intervals](results/foreground_contrasts.csv). The greater and grow groups use target width ratios above 1 and above 1.1 respectively. Wrong direction tests a forced approach on shrinkage beyond 10%. The grouping simulates a direction instruction. The rows include predictions on every case. No target width enters prediction. The constant baseline uses each training fold's median ratio among growing objects. Paired intervals use 10,000 pair bootstraps of held-out differences, conditioned on fits.
- [Development geometry](results/synthetic_summary.csv) and [rows](results/synthetic.csv). [Second seed with wider obstructions](results/stress_summary.csv) and [rows](results/stress.csv). Both generate 200 independent base configurations, reusing each for five conditions. The hidden and front cases have the same observations but different intended surfaces. The front target is a hypothetical contact on the observed blocker. No model inference or photographs enter these analytic tests. They assess 3D vector error, axial error, projected midpoint error and scale error. Distances are meters in the simulated camera frame only. The scale-only baselines are converted to vectors with a common local source-depth estimate. The pixel baseline uses individual depths at both contacts.
- All findings are exploratory. Physical measurements and unprompted user intent are missing from ReS. No competing generative model was rerun. The strongest direction baseline by mean annotated enlargement error is the constant training median. Neither the new optional modes nor their intervention thresholds are established as generally superior.
