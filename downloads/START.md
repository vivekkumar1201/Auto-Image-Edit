# Relocation Studio for Apple Silicon

Use an arm64 Python 3.12 in macOS Terminal. From the extracted project directory, run the following commands.

```sh
bash mac-studio.sh setup
bash mac-studio.sh run
```

Setup installs dependencies into `.venv-mac` and downloads about 424 MiB of verified weights. Open `http://127.0.0.1:3000` in a browser on the Mac. After setup you can disconnect from the internet, import a photo, drag an object to a new contact point and save the final PNG. Press Control-C in Terminal to stop. All inference uses the Mac CPU. This build uses pretrained models and requires no training.

Run `bash mac-studio.sh benchmark` to measure a first edit and a repeat edit with the models already in memory. It processes the bundled 500 × 500 photo through the studio API and saves `report.json` and `final.png` in a new `device-results-*` directory. The report includes stage times, elapsed edit time from import through PNG export (excluding process startup), automatic scale, and process peak resident memory. The benchmark blocks Python socket connections and DNS lookups. For a fully disconnected device test, turn off network access after setup. The reported scale is a prediction on an unpaired photograph.

Choose **Calibrated · depth and drag** for the two-feature predictor. **Depth ratio · check surface** is the default.

After a point edit, choose **Refine selection with a box**. The editor highlights the current cutout on the source photo. Draw around the entire object to rerun segmentation, depth, filling and placement with the same destination. The option is available for every point selection. A low MobileSAM score adds a hint, but a high score can still correspond to the wrong object.

## Inspect a translation

Under **Object size** choose **Translation · surface check** for a drag with no extra cue. Choose **Translation · toward camera** to request enlargement, or **Translation · same surface** for a continuous floor. Drag the selection to the new position of its base. Choose **Projection** and **Download trajectory** after placement. Depth change is a prediction. The dots are projected samples of an assumed straight path. They do not track real motion.

The new options were tested on Linux CPU. Run the local benchmark above for device timings of the default edit. Use the browser to try the new modes.

## V2 on-device pipeline (research build)

After `setup`, run `bash mac-studio.sh setup-v2` once with the network on. It installs GeoCalib and Core ML tools
and caches the GeoCalib weights. Then run `bash mac-studio.sh benchmark-v2`. It times the V2 pipeline on CPU, MPS
and the Core ML execution provider and checks that each agrees with CPU. It also times the drag preview, LaMa and
int8 depth, then converts and validates a Core ML segmentation encoder. Reports go to `results-device/` and
`models-coreml/export_report.json`. The V2 scale model was fitted on the ReS benchmark with annotated masks. The
V2 pipeline is not yet part of the browser studio.
