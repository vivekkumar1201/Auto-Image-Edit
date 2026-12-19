# Relocation Studio

Move an object toward or away from the camera in a single photograph. Drag from the object to the point where its base should land. The editor estimates depth at both positions, adjusts the object’s size, fills the space it vacated and saves the composite. Inference runs locally after the initial model download.

[Run on Apple Silicon](#run-on-an-m4-pro-macbook) · [Run on Linux](#run-the-studio) · [Research paper](paper/journal/manuscript.pdf) · [Experiments and results](paper/journal/README.md) · [All studies](paper/README.md) · [V2 research build](#v2-research-build-december-2026)

## V2 research build (December 2026)

V2 studies whether an object's new size can be inferred automatically from a drag by combining monocular depth, support planes, the horizon and calibrated uncertainty. It runs on a CPU. Earlier versions below are kept unchanged.

- **Manuscript (V2.3, IEEE format, with Amendments 2 and 3):** [PDF](paper/v2/manuscript.pdf) · [Word](paper/v2/manuscript.docx) · [LaTeX source](paper/v2/manuscript.tex) · [Overleaf ZIP](downloads/Object-Relocation-V2-Overleaf.zip) · [figures](paper/v2/figures/)
- **Documents:** [index](docs/v2/README.md) · [pre-registration](docs/v2/PREREGISTRATION.md) · [results](docs/v2/PHASE5_RESULTS.md) · [on-device](docs/v2/PHASE6_ONDEVICE.md) · [progress](docs/v2/PROGRESS.md)
- **Code:** `geometry/` (support planes, horizon), `translation_v2/` (hypotheses, reliability, fusion, calibration), `ondevice/` (cached pipeline and benchmark), `experiments/v2/` (extraction and evaluation)

The results below are measured on the 162 ReS moves with pair-grouped 5-fold cross-validation and 95 % pair-cluster bootstrap intervals.

| Finding | Result |
|---|---|
| Fused estimator E12 vs depth ratio E2 (primary, pre-registered) | −0.019 [−0.044, +0.005] mean \|Δlog s\|, not significant |
| Best automatic arm (E12) | 0.243 mean \|Δlog s\|; 0.243–0.256 across RANSAC seeds |
| Large enlargements (n = 13) | every automatic arm 0.51–0.57: unsolved |
| Large reductions, s < 0.67 (n = 26) | every automatic arm 0.46–0.55, overestimated by about +0.45 log: unsolved |
| Coverage of the 80 % interval after conformal calibration | 0.77 (0.57 before) |
| Abstention from predicted uncertainty | uninformative (Spearman ρ ≈ 0.05) |
| Drag preview, Linux x86-64 CPU | 6.4 ms p50, 7.6 ms p95 |

No Apple Silicon numbers exist yet. To measure them on an M4 Pro:

```bash
bash mac-studio.sh setup
```

```bash
bash mac-studio.sh setup-v2
```

```bash
bash mac-studio.sh benchmark-v2
```

## Current manuscript

**Estimating 3D Object Translation from a Single Drop Point Using Competing Support Surfaces**

[PDF](paper/journal/manuscript.pdf) · [Editable Word](paper/journal/manuscript.docx) · [LaTeX](paper/journal/manuscript.tex) · [Overleaf ZIP](downloads/Object-Translation-Overleaf.zip) · [Code](paper/journal/study/) · [Measurements](paper/journal/results/)

A single drop can refer to the visible surface or to the floor behind it. The [two-candidate estimator](paper/journal/study/support.py) compares local depth with a plane extrapolated from the first half of the drag. The paper evaluates which edits would benefit most from asking the user to choose a surface. This ranking experiment runs offline. The editor's interactive modes are described below.

![Two possible contacts from paired surface fits and local depth](paper/journal/figures/choice.png)

| Evidence | Finding | What was measured |
|---|---|---|
| [162 edits on 100 ReS pairs](paper/journal/results/depth_summary.csv) | Fixed size 41.13%, calibrated outdoor 30.46%, calibrated indoor 32.00% | Mean apparent width error with supplied masks. The outdoor fit gave 61.22% with simulated point selections. |
| [400 simulated scenes](paper/journal/results/budget.csv) | 0.758 m without questions, 0.515 m for ranked questions, 0.576 m for random eligible questions | Mean 3D error with a budget of 100 correct simulated responses. |
| [400 additional scenes](paper/journal/results/shift_summary.csv) | The ranking advantage fell to 0.006 m under combined perturbations. | The interval included zero with taller obstacles and correlated depth bias. |
| [Ten warm edits](paper/journal/results/timing.csv) | 5.04 ms for candidate estimation within 2.63 s per edit | Linux CPU, 384-pixel long edge. Apple Silicon timings remain unmeasured. |

The photographic benchmark lacks measured 3D contacts. The study uses simulated responses and leaves human validation and matched runs of competing generative editors open. See the [table-by-table evidence map](paper/journal/README.md) and [research history](paper/README.md).

## Inferring object translation

![Contact-depth estimation, surface checks, optional direction, and projection of a single 3D displacement](docs/figures/translation.png)

The experimental translation unit predicts motion along the camera axis from a selected object and its destination. **Translation · surface check** evaluates nearby depth planes, **Translation · same surface** assumes the object stays on the same support, and **Translation · toward camera** supplies an explicit direction. The projection view marks equal time steps. Export the trajectory as JSON after placement.

On 58 enlargement cases with annotated selections the direction mode reduced mean width error from 22.52% to 17.08%. A constant training-set growth factor reached 15.43%. With simulated point selections the direction mode raised error from 53.31% to 57.96%. The studio keeps the earlier default. The same-surface model works best on continuous planar support in controlled tests. These measurements do not validate physical travel on real photographs.

[Example stage outputs and trajectories](experiments/translation/example/) · [Translation study and reproduction](experiments/translation/README.md) · [Architecture PDF](docs/figures/translation.pdf) · [Editable SVG](docs/figures/translation.svg)

## Predicting scale from a drag

![MobileSAM and Depth Anything V2 feed two branches. The first predicts scale from two depth patches and vertical motion, then tests visibility. Big-LaMa restores the background in the second branch.](docs/figures/calibrated-relocation.png)

**Figure 1.** Choose **Calibrated · depth and drag** for this experimental path. A point on the dog selects it and the release point specifies its new base. The [scale model](scale_model.py) combines the log depth ratio with the vertical displacement divided by image height. The result here is 1.304×. The depth used for occlusion stays independent of the predicted size.

[Full-resolution PNG](docs/figures/calibrated-relocation.png) · [Paper figure (PDF)](docs/figures/calibrated-relocation.pdf) · [Editable vector (SVG)](docs/figures/calibrated-relocation.svg)

We evaluated eight rules on 162 directed moves from 100 ReS pairs. The numbers below give mean absolute percentage error in apparent width. Smaller values are better. Each row covers all moves. Both directions of a pair stay together in five-fold cross-validation.

| Placement | Supplied mask | Simulated click + MobileSAM |
| --- | ---: | ---: |
| Fixed size | 41.13% | 73.31% |
| Depth at cursor with fixed-size fallback | 30.16% | 61.66% |
| Calibrated depth and drag | 30.46% | 61.22% |

Both depth rules improve on fixed size. The paired intervals leave their ranking uncertain. Only 35 of 162 click-based calibrated placements are within 10% of the reference width. Endpoints come from the reference silhouettes. This study measures image geometry and does not establish physical depth accuracy or user preference. The editor uses a separate [fit on all pairs](scale_weights.json) after evaluation.

[Experiment protocol](experiments/scale/README.md) · [All scores](experiments/scale/results/summary.csv) · [Paired intervals](experiments/scale/results/contrasts.csv)

### Refining a selection

After a point edit, choose **Refine selection with a box**. The editor highlights the current cutout on the source photo. Draw around the entire object to rerun segmentation, depth, filling and placement with the same destination. The option is available for every point selection. A low MobileSAM score adds a hint, but a high score can still correspond to the wrong object.

On the same 162 moves, boxes simulated by expanding the annotated source bounds by 10% on each side reduced mean calibrated width error from 61.22% to 35.00%. In the 58 enlargement cases, error fell from 53.31% to 25.06%. These boxes expose information about the source extent. The original one-drag result remains 61.22%. The [selection study](experiments/scale/README.md#follow-up-on-source-selection) includes less precise boxes and tests how often a correction helps.

## Default support check

![Two branches share a MobileSAM object mask and a Depth Anything V2 depth map. The foreground branch estimates scale and visibility. The background branch fills the former object location with Big-LaMa. Alpha compositing produces the edited photo.](docs/figures/relocation-architecture.png)

**Figure 2.** One point-prompt edit of the bundled photograph. The drag starts on the dog at (291, 300) and ends on the ground at (156, 443). The white and teal dots on the foreground depth map mark the source and target contact points. Estimated support depths of 8.65 m and 6.10 m give a scale factor of 1.418× using the unrounded values. The white region in the background photograph visualizes the inpainting mask. Big-LaMa receives the RGB image and mask separately. The optional contact shadow is off for this edit.

[Full-resolution PNG](docs/figures/relocation-architecture.png) · [Paper figure (PDF)](docs/figures/relocation-architecture.pdf) · [Editable vector (SVG)](docs/figures/relocation-architecture.svg)

The foreground model treats the selected object as a flat cutout anchored at the bottom center of its mask’s bounding box. At the drop point, the editor compares local depth with nearby surface estimates. When those disagree, it asks for a tap on the intended surface. Nearer scene pixels can then occlude the relocated cutout. The background branch uses the source photo and a slightly expanded object mask to reconstruct the vacated area.

[Model inference](studio_models.py) · [Support selection](placement.py) · [Warp and compositing](relocate.py) · [Studio stages and exports](studio.py)

## Using the editor

Import an RGB photo and select the indoor or outdoor depth model. In **Drag object to destination**, press on the object and release at its new base. On a touchscreen, tap the object and then its destination. For a tighter selection use **Draw box**. The editor processes a working copy up to 1024 px on the long edge. Select a stage thumbnail to inspect or save its output.

![Original and automatically relocated object from one RGB photo](single-photo-example.jpg)

| Stage | Processing | Available output |
| --- | --- | --- |
| Selection | MobileSAM TinyViT with a point or box prompt | Binary mask and transparent PNG cutout |
| Scene depth | Depth Anything V2 Small metric, indoor or outdoor | Depth heatmap and aligned float32 array in estimated meters |
| Removal | Big-LaMa over a size-adaptive dilated source mask | Inpainted clean plate |
| Placement | Support-depth ratio or calibrated depth and drag about the bottom-center anchor | Projected footprint, direction, estimated distances and scale |
| Compositing | Depth comparison with nearer scene pixels, optional soft contact ellipse, alpha blending | Visibility map, shadow opacity and final PNG |

### Run on an M4 Pro MacBook

Download the [Mac editor ZIP](downloads/Relocation-Studio-Translation-Mac.zip) or clone the repository. Use an arm64 Python 3.12 in macOS Terminal. From the extracted project directory, run:

```sh
bash mac-studio.sh setup
bash mac-studio.sh run
```

Setup installs dependencies into `.venv-mac` and downloads about 424 MiB of verified weights. Open `http://127.0.0.1:3000` in a browser on the Mac. After setup you can disconnect from the internet, import a photo, drag an object to a new contact point and save the final PNG. Press Control-C in Terminal to stop. All inference uses the Mac CPU. This build uses pretrained models and requires no training.

Run `bash mac-studio.sh benchmark` to measure a first edit and a repeat edit with the models already in memory. It processes the bundled 500 × 500 photo through the studio API and saves `report.json` and `final.png` in a new `device-results-*` directory. The report includes stage times, elapsed edit time from import through PNG export (excluding process startup), automatic scale, and process peak resident memory. The benchmark blocks Python socket connections and DNS lookups. For a fully disconnected device test, turn off network access after setup. The reported scale is a prediction on an unpaired photograph.

### Run the studio

Use Python 3.12 from the repository root. On Linux CPU, install the CPU builds of torch and torchvision first. On an Apple Silicon Mac, the normal PyPI builds are suitable for the CPU path used here.

```sh
python3 -m venv .venv
source .venv/bin/activate
# Linux CPU only
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements-studio.txt
python studio_models.py
python studio.py
```

Open `http://127.0.0.1:3000` on the machine running the server. The four model files occupy about 424 MiB. Set `RELOCATION_MODELS` before both setup and launch to override the default cache directory. Checkpoints are downloaded once, verified against pinned SHA-256 digests and run locally. The development server keeps the four most recently used runs in RAM. Save outputs before restarting. For this prepared cloud instance, run `RELOCATION_MODELS=/workspace/models /workspace/pipeline-env/bin/python studio.py` from the repository root.

To verify the real checkpoints on a fresh installation, run `python check_studio.py`. It checks both metric depth models, the mask and cutout, source filling, depth export, placement and compositing. Run `python -m unittest -v` for the geometry and support-selection tests.

With the box prompt in `check_studio.py`, the 500 × 500 sample produced an estimated 8.57 m source and 6.10 m destination at pixel (156, 443), giving 1.405× scale. These are model predictions. The support sampler assumes the selected object's bounding-box base rests on a visible surface. The editor samples below the source contact and can use consistent depth inside the bottom of a cropped object. At the destination it checks the local depth against inverse-depth planes fitted to connected regions on either side. If the local patch fails or supported depths differ by more than 25%, the editor asks for a tap on a nearby visible part of the intended surface and projects that surface back to the original drop point. This is a geometric heuristic. A wide obstruction can hide every alternative surface. Large scale changes magnify existing pixels. Inpainting can miss cast shadows outside the removal mask. The shadow control approximates contact darkening. It does not estimate scene illumination.

Model sources are [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) via the [Depths-CPP metric ONNX exports](https://github.com/Geekgineer/Depths-CPP), and [LaMa](https://github.com/advimman/lama) via the [Big-LaMa TorchScript release](https://github.com/Sanster/models/releases/tag/add_big_lama). The sample photograph comes from the [Torchvision example gallery](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/gallery/assets/dog1.jpg).

![Relocation Studio after processing the sample photograph](studio-view.png)

## Earlier visible-mask evaluation

The placement benchmark runs the studio on 162 directed moves across 100 ReS photo pairs. It compares fixed size, depth at the drop pixel, and support selection with and without a scripted reference tap. It repeats the evaluation with dataset masks and with point-prompted MobileSAM masks. The report gives completed and unresolved counts and compares width errors on the same cases.

[Results and reproduction commands](experiments/placement/README.md) · [Per-move results with MobileSAM](experiments/placement/results/point-prompt/photographic.csv) · [Per-move results with dataset masks](experiments/placement/results/photographic.csv)

## Support-aware relocation study

The follow-up study reviews 2024–2026 placement and editing methods and examines how the intended support can differ from the visible depth at the drop point. It includes an architecture proposal, a failure analysis and a photographic evaluation protocol. Run `python benchmark_support.py` to reproduce its five constructed cases.

[Paper (PDF)](paper/support-aware/manuscript.pdf) · [Editable draft](paper/support-aware/manuscript.docx) · [Literature and gap analysis](paper/support-aware/survey.md) · [Architecture](paper/support-aware/architecture.png)

## Original geometry study

The paper evaluates the original geometry baseline on 20 synthetic moves. Run `python benchmark_scale.py` from the repository root to reproduce its diameter-error table. The model-backed studio above extends that baseline with segmentation, estimated depth and learned inpainting.

[Paper (PDF)](paper/manuscript.pdf) · [Editable Word draft](paper/manuscript.docx) · [Manuscript source](paper/manuscript.md) · [Research survey](RESEARCH.md)

## Earlier geometry baseline

Open index.html for the interactive horizon experiment. It copies an outlined object. The standalone Python pipeline below moves it and fills its old location. Both use the bottom center of the selection as the floor contact.

## Cloud or Mac setup

Use Python 3.12. From this directory run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python relocate.py court.png moved.png --box 25 35 31 31 --target 150 100 --horizon 20
python relocate.py court.png moved-depth.png --mask ball.png --target 150 100 --depth z.npy
```

Replace the filenames and example pixel coordinates with your own. Use upright images with orientation baked into pixels. Coordinates start at top left. The box contains x, y, width and height for GrabCut. Alternatively supply a grayscale PNG with object 255 and background 0. Choose a new output path each run.

For a level camera and flat floor, give the horizon row in pixels. For depth mode provide an aligned H×W NumPy array of positive optical-axis distances in consistent units. Unknown values can be zero. The code checks a small patch below each contact and rejects sparse or mixed support. A relative disparity visualization cannot supply these ratios. A 5% tolerance for nearer occluders is a starting heuristic. The object is a flat cutout, clipped at frame edges. OpenCV Telea fills small holes but can smear structured backgrounds. Include a separate shadow-removal stage in future work.

## Reading Background Reprojection

The earlier background reprojection manuscript discussed in [the current paper](paper/journal/manuscript.pdf) simulates a camera change with a preserved foreground. Here the camera stays fixed and one instance moves. The paper's Wide2Long pairs measure a different task. Section 4 reports a 450/50/100 split. Table 3 gives the following 512-pixel results.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Identity |15.52|0.6286|0.3754|
| Crop 1.1× |16.07|0.6358|0.3544|
| Full |12.95|0.5501|0.5641|

The proposed background-compression measurement has zero valid cases. Baselines have only 19. Report detection coverage alongside conditional errors. The perspective baseline uses zero strength and duplicates identity. The 81.20% mean size error has a 251.27 percentage-point standard deviation, so inspect outliers and report medians. These are paper results, not a replication.

Table 4 supports testing layered visibility and alpha compositing. Removing redundancy reduction improved SSIM to 0.5799. Changing CoAtNet or removing the alpha filter shifted SSIM by less than 0.002. Evaluate edge quality directly before funding matting training. Table 7 favors disabling plane scaling in that experiment. This does not test rigid-object scale under a specified move. Table 9 ranks IWOA last under an equal budget. Section 3.7's per-image predictor was untrained. Start with analytic projection and two layers. Relative Depth Anything V2 Small output needs calibration or a metric replacement.

## Training decision

Use held-out real moves and the protocol in RESEARCH.md. Compare fixed size, known geometry and estimated geometry with identical masks. Record contact and diameter errors before inpainting. If errors cluster around mixed surfaces, train a small support-confidence model on labeled valid/invalid contact patches with scenes split by location. An Apple Silicon Mac can use PyTorch MPS when available for that experiment. No training or GPU is needed for this baseline.
