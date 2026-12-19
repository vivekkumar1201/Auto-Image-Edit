"""Phase 6 benchmark of the V2 on-device pipeline. Run it on the Apple M4 Pro with:

    bash mac-studio.sh benchmark-v2        (or: python -m ondevice.benchmark --out results-device)

For each backend (CPU baseline; MPS and the Core ML execution provider when available), it measures:
  * cold and warm latency for depth, MobileSAM encode and decode, GeoCalib, and the drag preview (p50/p95 over
    60 drops);
  * the cache hit path;
  * peak memory and model sizes;
  * agreement with the CPU baseline (depth relative error, mask IoU, horizon line, scale).

Optional: LaMa inpainting (--lama) and int8 depth (--depth-int8 PATH; created there if missing).
Network access is blocked while it runs. The report records the machine; `apple_silicon` is true only on arm64 macOS.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ondevice.backends import apple_silicon, chip, peak_memory, sync
from ondevice.cache import Cache
from ondevice.pipeline import Models, Session

SAMPLE = REPO / "studio_assets" / "sample.jpg"
CLICK = (291, 300)  # V1 benchmark click on the 500x500 sample (benchmark_device.py), rescaled below


def block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError(f"Benchmark attempted network access: {event}")


def file_mib(p):
    return round(Path(p).stat().st_size / 2 ** 20, 1)


def drops(mask, shape, n=60):
    h, w = shape
    ys = np.linspace(int(0.55 * h), h - 2, 6).astype(int)
    xs = np.linspace(int(0.1 * w), int(0.9 * w), n // 6).astype(int)
    return [(int(x), int(y)) for y in ys for x in xs]


def run_backend(photo, torch_backend, ort_backend, depth_model=None, repeats=3):
    models = Models(torch_backend, ort_backend, depth_model=depth_model)
    rec = dict(torch_device=models.device, ort_providers=models.providers)
    cold = Session(models, Cache(enabled=False))
    t = time.perf_counter(); cold.open(photo); sync(models.device)
    rec["cold_open_s"] = time.perf_counter() - t
    rec["cold_stages_s"] = dict(cold.timings)
    scale = 384 / max(photo.shape[:2])
    mask, score = cold.select(point=[round(CLICK[0] * scale), round(CLICK[1] * scale)])
    warm = {k: [] for k in ("depth", "sam_encode", "horizon", "sam_decode")}
    for _ in range(repeats):  # models loaded: the network cost of each new photo
        s = Session(models, Cache(enabled=False)); s.open(photo); s.select(point=[round(CLICK[0] * scale), round(CLICK[1] * scale)])
        for k in warm:
            warm[k].append(s.timings.get(k, np.nan))
    rec["warm_stages_s"] = {k: float(np.median(v)) for k, v in warm.items()}
    cdir = tempfile.mkdtemp()
    Session(models, Cache(cdir)).open(photo)
    t = time.perf_counter(); hit = Session(models, Cache(cdir)).open(photo); rec["cache_hit_open_s"] = time.perf_counter() - t
    hit.use_mask(mask)
    lat, scales = [], []
    for q in drops(mask, hit.depth.shape):
        try:
            r = hit.drag(q); lat.append(hit.timings["drag"]); scales.append(r["scale"])
        except ValueError:
            pass
    rec["drag_ms_p50"], rec["drag_ms_p95"] = 1e3 * float(np.median(lat)), 1e3 * float(np.percentile(lat, 95))
    rec["drag_n"] = len(lat)
    rec["memory"] = peak_memory(models.device)
    rec["_outputs"] = dict(depth=cold.depth, mask=mask > 0, horizon=cold.horizon[0], scales=np.array(scales), score=score)
    return rec


def agreement(ref, other):
    a, b = ref["_outputs"], other["_outputs"]
    rel = np.abs(b["depth"] - a["depth"]) / a["depth"]
    la, lb = a["horizon"] / np.linalg.norm(a["horizon"]), b["horizon"] / np.linalg.norm(b["horizon"])
    n = min(len(a["scales"]), len(b["scales"]))
    return dict(depth_rel_err_median=float(np.median(rel)), depth_rel_err_max=float(rel.max()),
                mask_iou=float((a["mask"] & b["mask"]).sum() / max(1, (a["mask"] | b["mask"]).sum())),
                horizon_line_max_abs=float(np.abs(la - lb).max()),
                drag_scale_max_abs_log=float(np.abs(np.log(b["scales"][:n] / a["scales"][:n])).max()) if n else None)


def lama(photo, mask, device):
    import torch
    from studio_models import removal_mask, verified
    model = torch.jit.load(str(verified("big-lama.pt")), map_location=device).eval()
    h, w = mask.shape; hole = removal_mask(mask)

    def tensor(a):
        padded = cv2.copyMakeBorder(a, 0, -h % 8, 0, -w % 8, cv2.BORDER_REPLICATE)
        return (torch.from_numpy(padded.copy()).float() / 255.).to(device)
    rgb = tensor(photo[:, :, ::-1].copy()).permute(2, 0, 1)[None]
    times = []
    with torch.inference_mode():
        for _ in range(3):
            t = time.perf_counter(); out = model(rgb, tensor(hole)[None, None]); sync(device); times.append(time.perf_counter() - t)
    return dict(device=device, first_s=times[0], warm_s=float(np.median(times[1:])),
                output=out[0, :, :h, :w].permute(1, 2, 0).clamp(0, 1).cpu().numpy())


def main(out, lama_on=False, depth_int8=None):
    import onnxruntime as ort
    import torch
    from studio_models import verified
    photo = cv2.imread(str(SAMPLE))
    report = dict(measured_on=dict(system=platform.platform(), machine=platform.machine(), chip=chip(),
                                   apple_silicon=apple_silicon(), python=platform.python_version(),
                                   torch=torch.__version__, onnxruntime=ort.__version__,
                                   ort_available_providers=ort.get_available_providers(),
                                   mps_available=bool(torch.backends.mps.is_available())),
                  sample=f"{SAMPLE.name} {photo.shape[1]}x{photo.shape[0]}, geometry at 384 px",
                  model_sizes_mib={n: file_mib(verified(n)) for n in ("outdoor.onnx", "mobile_sam.pt", "big-lama.pt")
                                   if (Path.home() / ".cache/relocation-studio" / n).exists()},
                  backends={})
    gc = Path(torch.hub.get_dir()) / "geocalib" / "pinhole.tar"
    if gc.exists():
        report["model_sizes_mib"]["geocalib-pinhole.tar"] = file_mib(gc)
    configs = [("cpu", "cpu")]
    if torch.backends.mps.is_available():
        configs.append(("mps", "cpu"))
    if "CoreMLExecutionProvider" in ort.get_available_providers():
        configs.append(("mps" if torch.backends.mps.is_available() else "cpu", "coreml"))
    runs = {}
    for tb, ob in configs:
        name = f"torch-{tb}_ort-{ob}"
        try:
            runs[name] = run_backend(photo, tb, ob)
        except Exception as e:  # report, do not hide, backend failures
            report["backends"][name] = dict(error=repr(e))
    if depth_int8:
        if not Path(depth_int8).exists():  # same recipe as experiments/v2/quantization.py
            from onnxruntime.quantization import QuantType, quantize_dynamic
            Path(depth_int8).parent.mkdir(parents=True, exist_ok=True)
            quantize_dynamic(str(verified("outdoor.onnx")), str(depth_int8), weight_type=QuantType.QInt8,
                             per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])
        try:
            runs["torch-cpu_ort-cpu_depth-int8"] = run_backend(photo, "cpu", "cpu", depth_model=depth_int8)
            report["model_sizes_mib"]["depth-int8.onnx"] = file_mib(depth_int8)
        except Exception as e:
            report["backends"]["torch-cpu_ort-cpu_depth-int8"] = dict(error=repr(e))
    ref = runs.get("torch-cpu_ort-cpu")
    for name, rec in runs.items():
        if ref is not None and rec is not ref:
            rec["agreement_with_cpu"] = agreement(ref, rec)
    for name, rec in runs.items():
        rec.pop("_outputs")
        report["backends"][name] = rec
    if lama_on and ref is not None:
        mask = Session(Models("cpu", "cpu"), Cache(enabled=False)).open(photo).select(
            point=[round(v * 384 / max(photo.shape[:2])) for v in CLICK])[0]
        small = cv2.resize(photo, mask.shape[::-1], interpolation=cv2.INTER_AREA)
        res = {d: lama(small, mask, d) for d in (["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"])}
        if "mps" in res:
            res["mps"]["max_abs_vs_cpu"] = float(np.abs(res["mps"]["output"] - res["cpu"]["output"]).max())
        report["lama"] = {d: {k: v for k, v in r.items() if k != "output"} for d, r in res.items()}
    out.mkdir(parents=True, exist_ok=True)
    tag = "apple" if apple_silicon() else platform.machine()
    path = out / f"ondevice_{tag}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(json.dumps(report, indent=1, default=float))
    print("Saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results-device"))
    ap.add_argument("--lama", action="store_true")
    ap.add_argument("--depth-int8", type=Path)
    a = ap.parse_args()
    sys.addaudithook(block_network)
    main(a.out, a.lama, a.depth_int8)
