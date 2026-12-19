"""Phase 6: effect of int8 dynamic quantisation of the depth network on V2 scale accuracy (ReS, CV).

Accuracy is hardware-independent up to floating-point noise, so this runs anywhere. Latency must be measured on
the target device (ondevice/benchmark.py --depth-int8). Steps: quantise outdoor.onnx (onnxruntime
quantize_dynamic, QInt8 per-channel weights, MatMul/Gemm only); recompute the depth cache; re-extract hypotheses (same RANSAC
seeds); re-run the Phase 5 evaluation unchanged.

PYTHONPATH=. python experiments/v2/quantization.py DATA_ROOT /home/user/v2-cache /home/user/v2-cache-int8 experiments/v2/results/quantization
"""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(root, cache, qcache, out):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from data import load_photo
    from ondevice.pipeline import run_depth
    from studio_models import verified
    out.mkdir(parents=True, exist_ok=True); qcache.mkdir(parents=True, exist_ok=True)
    qmodel = qcache / "outdoor-int8.onnx"
    if not qmodel.exists():
        quantize_dynamic(str(verified("outdoor.onnx")), str(qmodel), weight_type=QuantType.QInt8, per_channel=True,
                         op_types_to_quantize=["MatMul", "Gemm"])  # ConvInteger has no CPU kernel: convs stay fp32
    sess = ort.InferenceSession(str(qmodel), providers=["CPUExecutionProvider"])
    rel = []
    for f in sorted(cache.glob("*.npz")):
        with np.load(f) as z:
            ref, ann = z["depth"], z["annotation"]
        d = run_depth(sess, load_photo(root, f.stem))
        rel.append(float(np.median(np.abs(d - ref) / ref)))
        np.savez(qcache / f.name, depth=d, annotation=ann)
    hyp = out / "hypotheses_res_h3_int8.json"
    env = dict(PYTHONPATH=str(REPO), PATH="/usr/bin:/usr/local/bin")
    subprocess.run([sys.executable, str(REPO / "experiments/v2/extract.py"), str(root), str(qcache), str(hyp),
                    "--horizons", str(REPO / "experiments/v2/results/geocalib_res.json"), "--registered"],
                   check=True, env=env)   # registered features, so the int8 run is comparable to results/phase5
    subprocess.run([sys.executable, "-W", "ignore", str(REPO / "experiments/v2/phase5.py"), str(hyp), str(out / "phase5")],
                   check=True, env=env)
    info = dict(size_mib_fp32=round(verified("outdoor.onnx").stat().st_size / 2 ** 20, 1),
                size_mib_int8=round(qmodel.stat().st_size / 2 ** 20, 1),
                depth_median_rel_err_per_photo=dict(median=float(np.median(rel)), p90=float(np.percentile(rel, 90)),
                                                    max=float(np.max(rel))))
    (out / "quantization.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "cache", "qcache", "out"):
        ap.add_argument(n, type=Path)
    a = ap.parse_args(); main(a.data, a.cache, a.qcache, a.out)
