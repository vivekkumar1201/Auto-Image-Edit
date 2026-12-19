# Local editor timings

[Studio run](studio.json) · [Placement study run](placement.json) · [Shared final image](final.png)

These are two historical Linux x86-64 CPU runs of the same 500 × 500 Torchvision gallery sample with the default support rule. Both runs produced the same PNG. The second edit in each run reused loaded models. These observations measure execution on the cloud machine and provide no estimate of M4 Pro performance.

For a new device measurement, run `bash mac-studio.sh benchmark` on Apple Silicon after setup or `python benchmark_device.py` in a configured studio environment. See the [setup and measurement protocol](../../README.md#run-on-an-m4-pro-macbook).

[Table 18 measurements](../../paper/journal/results/timing.csv) use another protocol with ten warm 384-pixel edits and the offline two-candidate estimator. Keep those results separate.
