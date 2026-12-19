# Predicting apparent width from a drag

The placement study at revision 027c952 scored visible bounding-box width. This experiment uses the full target mask where an amodal annotation exists, and repeats the analysis with the earlier visible-only convention. Target extent determines the simulated endpoint and evaluation label. At inference only the resulting location is available to the scale model.

## Reproduce the results

Use Python 3.12 and the studio requirements, with the four pinned checkpoints installed. From the repository root, set RELOCATION_MODELS if using a custom model directory. Use an empty cache for a new image set, model revision or preprocessing setting.

```sh
export PYTHONPATH=.
python experiments/placement/fetch_res.py ../res-data
python experiments/scale/prepare.py ../res-data ../scale-cache
python experiments/scale/evaluate.py ../res-data ../scale-cache ../run
python experiments/scale/evaluate.py ../res-data ../scale-cache ../run/visible --visible-only
python experiments/scale/diagnostics.py ../res-data ../scale-cache ../run > ../run/diagnostics.txt
python experiments/scale/strata.py ../run
python experiments/scale/render_audit.py ../res-data ../scale-cache ../run --output ../edits
python experiments/scale/photometry.py ../res-data ../edits ../run
python experiments/scale/gallery.py ../res-data ../scale-cache ../run ../gallery
python -m unittest -v
python check_studio.py
```

The full run caches only derived arrays for 162 source images. The gallery renders the first four tasks, from left to right showing source, reference, fixed size, calibrated with the annotated mask, and calibrated with a MobileSAM mask. The scoring pass uses alpha and geometry. The RGB audit uses Big-LaMa once per selection and renders every completed policy for the primary protocol. It checks agreement with the geometry pass and counts changes outside the hole and visible warp. The output option saves the fixed and calibrated PNGs for photometry. ReS photographs are available via the dataset authors and PixelMan under the source terms.

## What the numbers measure

The target point is the bottom center of the annotated destination box. Each row in the score file is one directed task, selection method and policy. Percentage error is 100 times the absolute difference between one and the ratio of predicted width to reference width, before clipping. IoU compares rendered opacity above 0.5 with the visible mask. DIoU uses visible bounding boxes and subtracts the normalized squared center distance from box IoU. Contact displacement is measured in working pixels. The cursor rule samples one destination pixel. Its fallback version uses unit scale if the source support is unavailable. Support selection can abstain, so compare it against other policies on matched moves.

## Full-color results

The primary run produced 2,527 renders across eight rules and two selections. The cursor and support rules abstained on 65 of the 2,592 attempts. Every rendered scale and mask IoU matched the geometry pass. No pixel outside the predicted removal mask and the relocated layer changed. This check depends on the predicted mask. In 68 of the 162 calibrated click edits, more than 10% of the annotated source object lay outside both regions and therefore remained unchanged. The background PSNR for click selection was 21.77 dB with calibration and 21.91 dB at fixed size.

## Output files

- [Method summaries](results/summary.csv) and [per-move scores](results/moves.csv) include unresolved attempts. Missing metrics correspond to abstentions or empty visible masks. A hit requires a returned prediction within 10% of the reference width.
- [Matched comparisons](results/contrasts.csv) use the same completed moves on both sides. Each difference is combined minus baseline. The bootstrap resamples photo pairs with predictions held fixed.
- [Full versus visible extent](results/visible/summary.csv) changes the training label, simulated drop anchor and width reference together. The same visible destination mask scores overlap in both runs.
- [Split weights](results/weights.json) hold one fit per test fold. Only the final all-data combined weights are used in the interactive editor via scale_weights.json. The evaluation never loads that file.
- [RGB audit](results/render_audit.csv) records pixel locality and the fraction of the annotated object outside both edit regions. This fraction cannot detect an inpainting artifact inside the hole.
- [RGB errors](results/rgb_errors.csv) and [summary](results/rgb_summary.csv) use the same regions across methods. Outside the union of the visible source and target masks the reference is the source photo. Inside the visible source mask minus the target mask the reference is the destination photo. PSNR pools squared errors over all included pixels and color channels before taking the logarithm. Camera and lighting changes can affect the second comparison. These are protocol-specific scores.
- [Subgroups](results/strata.csv) partition moves by the size change, availability of an amodal target, or discrepancy in the selected source width. These partitions use evaluation labels. [Within-group contrasts](results/change_contrasts.csv) compare calibrated and fixed width with 10,000 pair bootstrap draws per size-change group. Intervals are exploratory and unadjusted.
- [Cycle measurements](results/cycles.csv) use both real directions when available. [Endpoint perturbations](results/offsets.csv) use the same target width for all four five-pixel shifts.

Select **Calibrated · depth and drag** in the studio for the experimental estimator. The default support check keeps the original reference-tap workflow. The calibration was fit with the outdoor checkpoint and 384 px images. Use on the indoor checkpoint or other resolutions is exploratory.

## Check the saved evidence

Run `python experiments/scale/verify.py experiments/scale/results` with Python 3.12 to check fold assignments, reported means and medians, hit counts, RGB agreement, locality, evaluation regions and deployment weights. It needs only the standard library. Run it against the checked-in reference run. A new fit on a different backend can change the deployment coefficients.

To recreate the comparison plot and four-example figure after running the commands above, install Matplotlib and use `python experiments/scale/figures.py ../run ../gallery ../figures`. The architecture figure uses the bundled gallery sample, a point at (291, 300), an outdoor depth prediction and the calibrated rule at (156, 443).

## Follow-up on source selection

The correction study keeps the reference endpoint and five existing weight sets fixed. From the same source embedding, MobileSAM decodes the original point and three simulated source boxes. We replay the click and require bitwise agreement with every cached point mask. A tight box uses the inclusive bounds of the visible source annotation. For the other two prompts we extend **each side** by 10% or 25% of the corresponding source dimension, rounded to pixels and clipped at the frame. These are synthetic prompts derived from annotations. They supply more information than one click. They do not simulate the full range of user drawing errors.

Run these commands after the primary RGB audit, using the same paths as above.

```sh
export PYTHONPATH=.
python experiments/scale/prompts.py ../res-data ../scale-cache ../prompt-cache
python experiments/scale/selection_study.py ../res-data ../scale-cache ../prompt-cache ../run
python experiments/scale/prompt_changes.py ../run
python experiments/scale/selection_rgb.py ../res-data ../scale-cache ../prompt-cache ../run ../edits
# Optional, with Matplotlib installed
python experiments/scale/prompt_figure.py ../res-data ../scale-cache ../prompt-cache ../run ../edits ../prompt_examples.jpg
```

- [Prompt scores](results/prompt_moves.csv) include four scaling rules for each of four prompts per move. The rule only receives the resulting mask, depth and destination. Source IoU measures agreement with the original annotation. A remnant flag indicates over 10% of the annotated source outside both the removal region and the nonzero relocated opacity. It does not measure human perception.
- [Summaries](results/prompt_summary.csv) include two correction simulations. The first (`review`) substitutes the 10% box when the original MobileSAM score is below 0.80. We added `review25` after observing that the first cutoff rarely triggered. Its threshold is the lower quartile of scores on the four training folds for each held-out fold. Both assume that every prompted correction is accepted.
- [Paired differences](results/prompt_contrasts.csv) use 10,000 pair bootstrap samples on the calibrated rule. The random comparator averages over uniform random subsets with the same number of corrections as `review25`. For a corrected fraction f, its expected metric is (1−f) times the point metric plus f times the box metric. Intervals condition on this fraction, the fits and the chosen cutoffs.
- [Width changes](results/prompt_changes.csv) compare the calibrated point and 10% box within the same post hoc reference size groups as the main study. Ties mean identical absolute percentage error. The overall interval uses the original paired contrasts.
- [RGB region measurements](results/prompt_rgb_errors.csv) and [pooled scores](results/prompt_rgb_summary.csv) compare the original point renders with new 10% box renders under two-cue scaling. The quartile policy selects one of these outputs for each task. The 0% and 25% boxes are evaluated for geometry only.
