# Phase 6: on-device implementation (Apple M4 Pro)

**Status: built and tested on a Linux x86_64 CPU. No Apple Silicon measurement exists yet.** No folder on the
user's Mac was connected to the development session. Every number below comes from the cloud Linux container
unless it says otherwise. The Mac commands in §6 produce the Apple Silicon report.

## 1. Architecture

| Stage | Network | Backend on Mac (auto) | Fallback | Cached by image content |
|---|---|---|---|---|
| Metric depth | Depth Anything V2 Small (ONNX) | ONNX Runtime, Core ML execution provider | CPU EP | yes |
| Segmentation encoder | MobileSAM TinyViT | PyTorch MPS; Core ML export available (§4) | CPU | yes (image embedding) |
| Segmentation decoder | MobileSAM prompt decoder | PyTorch MPS | CPU | no (per click, ~45 ms CPU) |
| Horizon | GeoCalib pinhole | PyTorch MPS | CPU | yes |
| **Drag preview** | none: hypotheses, fusion, conformal interval | **CPU geometry** | — | — |
| Background fill | Big-LaMa (TorchScript) | PyTorch MPS (benchmarked with `--lama`) | CPU | no |

* Code: `ondevice/` (`backends.py`, `cache.py`, `pipeline.py`, `benchmark.py`, `export_coreml.py`).
* The pretrained networks are frozen. The translation and reliability components are trained separately
  (`experiments/v2/fit_artifact.py` → `studio_assets/v2_estimator.json`, 10 KB JSON, no pickle).
* The deployed estimator was refitted under Amendment 2 (`PHASE5_RESULTS.md` §11). It is now configuration c1
  (H1 and H2, gain fixed at 1, identity d0 = 0.05). Since Amendment 3 its interval has a constant width: ŷ ± 0.38
  at 80 % (×2.14 overall) and ± 0.84 at 95 %, from the leave-one-fold-out residuals (`fit_artifact.py --constant-interval`), chosen by nested selection
  over all 162 moves: 0.2416 vs 0.2422 for c3. The registered version was c3 (0.2414 vs 0.2415 for c1) and is kept in
  `experiments/v2/results/v2_estimator_registered.json`. Accuracy should be quoted from Phase 5 (cross-validated),
  never from fitting on ReS.

**Interaction model.** Opening a photo runs the three networks once and caches their outputs. A click runs only the
decoder. Every drag event runs only CPU geometry and fusion, which is why the preview can be interactive.

## 2. Parity with the research pipeline (`ReS p1_2`)

* The resized image is identical to `experiments/v2/data.load_photo`.
* Depth from the device pipeline equals the Phase 5 cache exactly (max |Δ| = 0).
* With the same RANSAC seed and the stored horizon, the hypotheses are identical.
* Two sources of difference remain, and both are documented:
  1. **GeoCalib is not deterministic between runs:** line coefficients differ by up to 3·10⁻³ on the same image.
     The horizon is cached per photo, so a session stays consistent.
  2. **RANSAC seed.** Phase 5 seeded each move from its name. The app uses a fixed seed (0) so the preview is
     deterministic. §5 measures how much this matters.
* A click at an interior point of p1_2's object gave a mask with IoU 0.49 against the annotation: only part of the
  object was selected. Automatic segmentation (Stage D) is not part of V2 yet, so the app shows the selection for
  the user to refine. The V1 box refinement is still available.

## 3. Latency on Linux x86_64 CPU (not Apple Silicon)

File: `experiments/v2/results/phase6/ondevice_linux_x86_64_cpu.json`, bundled 500×500 sample, geometry at 384 px.

| Stage | Cold (includes model load) | Warm (models loaded) |
|---|---|---|
| Depth (ORT CPU) | 0.69 s | 0.38 s |
| MobileSAM encode | 0.77 s | 0.75 s |
| GeoCalib | 1.16 s | 0.71 s |
| MobileSAM decode (per click) | — | 0.046 s |
| Reopen a cached photo | — | 0.007 s |
| **Drag preview** | — | **6.4 ms p50, 7.6 ms p95** (60 drops) |

* Process peak RSS: 1.6 GiB.
* Model sizes:
  * depth 94.4 MiB (int8: 34.0);
  * MobileSAM 38.8 MiB (Core ML fp16 encoder: 13.5; w8: 6.9);
  * GeoCalib 110.7 MiB;
  * Big-LaMa: not installed in this container.

The drag preview is well under a 16 ms frame budget on this CPU. Each new photo costs about 1.8 s of network time
here; caching removes it on reopen.

## 4. Quantisation and Core ML

**int8 depth** (`experiments/v2/quantization.py`, results in `experiments/v2/results/quantization/`):
* Method: onnxruntime dynamic quantisation, per-channel int8 weights on MatMul/Gemm only. The CPU EP has no
  ConvInteger kernel, so convolutions stay fp32.
* Size: 94.4 → 34.0 MiB.
* Depth change per photo: median relative error 1.1 % (p90 2.5 %, max 7.5 %).
* Effect on V2 accuracy (Phase 5 protocol, 162 moves, paired vs fp32):

| Arm | Δ mean \|Δlog s\| (int8 − fp32) | 95 % CI |
|---|---|---|
| E12 | +0.015 | [−0.000, +0.034] |
| E9 | +0.015 | [+0.002, +0.032] |
| E4 | +0.022 | [−0.005, +0.060] |

Most of the loss comes from a few moves where small depth changes flip the RANSAC plane (largest per-move change 1.08
in log scale). **Decision: fp32 depth stays the default. int8 is an option for low memory**, and its latency on the
M4 Pro still has to be measured (`--depth-int8`).

**Core ML** (`ondevice/export_coreml.py`): the MobileSAM image encoder converts to an ML Program on Linux.
* fp16 compute: 13.5 MiB.
* 8-bit linear weight quantisation (w8): 6.9 MiB.
* coremltools 9 needed a one-line fix for numpy ≥ 2 (`_patch_cast`).
* Prediction, accuracy (embedding error, mask IoU vs PyTorch) and latency on CPU_ONLY, CPU_AND_GPU and ALL (Neural
  Engine) **need macOS**: `--validate` refuses to run elsewhere.
* Depth uses the ONNX Runtime Core ML EP rather than a separate export. GeoCalib's optimiser loop is not
  exported; it runs on MPS.

## 5. Known issue: RANSAC instability

Phase 5 was re-run with four other seed schemes (outputs in `experiments/v2/results/seed_robustness/`): the app's
drop-point seed, and fixed seeds 0, 1, 2. These runs used the registered hypothesis features: to reproduce them, run `extract.py` with `--seed-mode`
and `--registered`.

| Seed scheme | E12 mean \|Δlog s\| | E12 − E2 (95 % CI) |
|---|---|---|
| move name (Phase 5) | 0.243 | −0.019 [−0.044, +0.005] |
| drop point | 0.246 | −0.015 [−0.036, +0.004] |
| fixed 0 | 0.249 | −0.013 [−0.035, +0.009] |
| fixed 1 | 0.246 | −0.016 [−0.038, +0.005] |
| fixed 2 | 0.256 | −0.006 [−0.025, +0.012] |

* The primary conclusion (not significant) holds under every seed. **The Phase 5 seed was the most favourable of the
  five.** The per-move sd across seeds has median 0.012, but 22 moves exceed 0.05 and the maximum is 0.32.
* A label-free check shows that more RANSAC trials reduce the spread (90th-percentile sd 0.073 → 0.047 → 0.032 at
  200/1,000/3,000 trials) at 4–11× the cost per move (37–102 ms on this CPU).
* The deployed model keeps the evaluated 200 trials. Changing the trial count changes the estimator's inputs, so it
  would need re-evaluation. **Next model iteration:** a deterministic plane extraction, or many trials, evaluated on
  the new dataset.

## 6. Running on the M4 Pro

From the extracted `Relocation-Studio-Mac` folder (`downloads/Relocation-Studio-Translation-Mac.zip`), in native
arm64 Terminal with Python 3.12:

```bash
bash mac-studio.sh setup
```

```bash
bash mac-studio.sh setup-v2
```

```bash
bash mac-studio.sh benchmark-v2
```

* `setup-v2` installs GeoCalib (pinned commit) and coremltools, and caches the GeoCalib weights.
* `benchmark-v2` writes `results-device/ondevice_apple_*.json`. It covers CPU, MPS and the Core ML EP, the cache,
  the drag preview, LaMa on CPU vs MPS, int8 depth, memory, and agreement with CPU. It then writes
  `models-coreml/export_report.json` (Core ML encoder validation on CPU, GPU and Neural Engine).
* Network access is blocked during the benchmark.

Send both JSON files back. They will be reported as Apple Silicon measurements, with the chip string the report
records. Backend failures (for example an op MPS does not support) are recorded in the report, not hidden.

## 7. Not done in Phase 6

* No Apple Silicon numbers (needs the user's Mac).
* No Core ML validation (needs macOS).
* The V2 pipeline is not yet wired into the studio web UI. That is the Phase 7/frontend work (brief §13).
* No training of lightweight replacement networks. The frozen pretrained networks already fit the interaction
  model (§1).
