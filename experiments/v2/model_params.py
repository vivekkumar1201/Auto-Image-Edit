"""Count the parameters of the three frozen networks from the weight files the on-device pipeline loads.

    python experiments/v2/model_params.py [OUT_JSON]

Depth: initialiser tensors of the ONNX graph. MobileSAM: all tensors and the image encoder alone. GeoCalib: tensors
in the checkpoint's model state. Nothing is estimated; a missing file is reported as such.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

STUDIO = Path.home() / ".cache/relocation-studio"
OUT = Path(__file__).resolve().parent / "results/paper_tables/params.json"


def tensors(state):
    if isinstance(state, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in state and isinstance(state[k], dict):
                return tensors(state[k])
        return {k: v for k, v in state.items() if hasattr(v, "numel")}
    return {}


def main(out=OUT):
    import onnx
    import torch
    res = {}
    p = STUDIO / "outdoor.onnx"
    if p.exists():
        g = onnx.load(str(p), load_external_data=False).graph
        res["depth_anything_v2_small_outdoor_onnx"] = int(sum(int(np.prod(t.dims)) for t in g.initializer))
    p = STUDIO / "mobile_sam.pt"
    if p.exists():
        sd = tensors(torch.load(p, map_location="cpu", weights_only=True))
        res["mobile_sam_total"] = int(sum(v.numel() for v in sd.values()))
        res["mobile_sam_image_encoder"] = int(sum(v.numel() for k, v in sd.items() if k.startswith("image_encoder.")))
    p = Path(torch.hub.get_dir()) / "geocalib" / "pinhole.tar"
    if p.exists():
        sd = tensors(torch.load(p, map_location="cpu", weights_only=False))
        res["geocalib_pinhole"] = int(sum(v.numel() for v in sd.values()))
    res["note"] = "parameter counts from the weight files; GFLOPs were not measured"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
