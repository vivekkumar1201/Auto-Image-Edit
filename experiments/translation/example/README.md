# One photographic example

The studio selected the [Torchvision gallery dog](../../../studio_assets/sample.jpg) at (291, 300) and moved the base to (156, 443). The outdoor depth model and selection were held fixed for four placements. The estimated widths use the deployment fit. These are examples of model behaviour on one photo.

| Source | MobileSAM | Depth display | Restored background |
|---|---|---|---|
| ![Source](source.png) | ![Mask](mask.png) | ![Depth](depth.png) | ![Filled background](plate.png) |

| Rule | Projected layer | Final composite | Predicted scale |
|---|---|---|---:|
| Depth and drag | ![Calibration](calibrated_placement.png) | ![Calibration result](calibrated_final.png) | 1.304× |
| Surface check | ![Surface check](trajectory_placement.png) | ![Check result](trajectory_final.png) | 1.304× |
| Same surface | ![Same surface](surface_placement.png) | ![Same surface result](surface_final.png) | 1.370× |
| Toward camera | ![Toward camera](foreground_placement.png) | ![Toward camera result](foreground_final.png) | 1.364× |

[Motion and depth estimates](../results/example.json) · [Trajectory controls](trajectory-ui.png) · [Box correction](refine-ui.png)

Run `PYTHONPATH=. python experiments/translation/example.py ../example-run` from the repository root with the studio weights installed. The output includes the stage images and a file named motions.json. The two interface screenshots were captured separately.
