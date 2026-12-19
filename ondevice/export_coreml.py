"""Export the MobileSAM image encoder (TinyViT, the per-photo segmentation cost) to Core ML.

    python -m ondevice.export_coreml --out models-coreml [--validate]

Produces mobile_sam_encoder_fp16.mlpackage (ML Program, fp16 compute), plus a variant with 8-bit linear weight quantisation (w8).
Conversion runs on any OS; --validate (prediction and comparison with PyTorch) needs macOS. Validation reports
the maximum embedding error and the mask IoU on the bundled sample, and times CPU_ONLY, CPU_AND_GPU and ALL
(Neural Engine) compute units. Only run --validate on the target Mac and report it as an Apple Silicon measurement.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def encoder():
    import torch
    from mobile_sam import sam_model_registry
    from studio_models import verified
    sam = sam_model_registry["vit_t"](checkpoint=str(verified("mobile_sam.pt"))).eval()
    example = torch.zeros(1, 3, 1024, 1024)
    return sam, torch.jit.trace(sam.image_encoder, example)


def _patch_cast():
    """coremltools 9 calls int() on a 1-element array, which numpy >= 2 rejects. Same logic, using .item()."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch import ops
    orig = ops._cast

    def _cast(context, node, dtype, dtype_name):
        x = ops._get_inputs(context, node, expected=1)[0]
        if x.can_be_folded_to_const() and not isinstance(x.val, dtype) and np.size(x.val) == 1:
            context.add(mb.const(val=dtype(np.asarray(x.val).item()), name=node.name), node.name)
            return
        orig(context, node, dtype, dtype_name)
    ops._cast = _cast


def convert(out):
    import coremltools as ct
    _patch_cast()
    sam, traced = encoder()
    out.mkdir(parents=True, exist_ok=True)
    mlm = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=(1, 3, 1024, 1024))],
                     outputs=[ct.TensorType(name="embedding")], convert_to="mlprogram",
                     compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS14)
    p16 = out / "mobile_sam_encoder_fp16.mlpackage"; mlm.save(str(p16))
    from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights
    q8 = linear_quantize_weights(mlm, OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric")))
    p8 = out / "mobile_sam_encoder_w8.mlpackage"; q8.save(str(p8))
    size = lambda p: round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2 ** 20, 1)
    return dict(fp16=str(p16), w8=str(p8), size_mib=dict(fp16=size(p16), w8=size(p8)))


def validate(out, info):
    import coremltools as ct
    import cv2
    import torch
    from mobile_sam import SamPredictor
    sam, _ = encoder()
    pred = SamPredictor(sam)
    img = cv2.imread(str(REPO / "studio_assets/sample.jpg"))
    pred.set_image(img, image_format="BGR")
    ref = pred.features.numpy()
    x = pred.model.preprocess(pred.transform.apply_image_torch(
        torch.as_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float())).numpy()
    point = np.array([[291, 300]]); labels = np.array([1])
    ref_mask = pred.predict(point_coords=point, point_labels=labels, multimask_output=False)[0][0]
    res = {}
    for variant in ("fp16", "w8"):
        for unit in ("CPU_ONLY", "CPU_AND_GPU", "ALL"):
            m = ct.models.MLModel(info[variant], compute_units=getattr(ct.ComputeUnit, unit))
            m.predict({"image": x})  # first call compiles
            ts = []
            for _ in range(5):
                t = time.perf_counter(); emb = m.predict({"image": x})["embedding"]; ts.append(time.perf_counter() - t)
            pred.features = torch.from_numpy(np.asarray(emb, np.float32))
            mask = pred.predict(point_coords=point, point_labels=labels, multimask_output=False)[0][0]
            res[f"{variant}_{unit}"] = dict(ms_median=1e3 * float(np.median(ts)),
                                            embedding_max_abs=float(np.abs(emb - ref).max()),
                                            mask_iou_vs_torch=float((mask & ref_mask).sum() / max(1, (mask | ref_mask).sum())))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("models-coreml")); ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    info = convert(a.out)
    if a.validate:
        if sys.platform != "darwin":
            sys.exit("--validate needs macOS (Core ML prediction is not available on this OS)")
        info["validation"] = validate(a.out, info)
        from ondevice.backends import chip
        info["measured_on"] = chip()
    (a.out / "export_report.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))
