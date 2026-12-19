"""CPU inference and pinned artifacts for the relocation studio."""
import hashlib
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL_DIR = Path(os.environ.get("RELOCATION_MODELS", Path.home() / ".cache/relocation-studio"))
RAW = "https://raw.githubusercontent.com/"
SAM = RAW + "ChaoningZhang/MobileSAM/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/"
DA2 = RAW + "Geekgineer/Depths-CPP/b5464894049a77b2caf210dfc1b4c15652194377/models/"
ARTIFACTS = {
    "mobile_sam.pt": (SAM + "mobile_sam.pt", "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"),
    "outdoor.onnx": (DA2 + "vits_metric_outdoor.onnx", "fa6aa97996b95a34145d07c852d6171eda9dddf862463f39228e609009654ecb"),
    "indoor.onnx": (DA2 + "vits_metric_indoor.onnx", "ba699a7b08da509c5d5882fdf77b4cdaa1b61dae4a60f4dbb08df24174aa7975"),
    "big-lama.pt": ("https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
                    "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"),
}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@lru_cache(maxsize=None)
def verified(name):
    path = MODEL_DIR / name
    if not path.is_file() or digest(path) != ARTIFACTS[name][1]:
        raise ValueError(f"Missing or damaged {name}. Run python studio_models.py")
    return path


def install():
    from shutil import copyfileobj
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in ARTIFACTS.items():
        path = MODEL_DIR / name
        if path.exists() and digest(path) == expected:
            continue
        with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as handle:
            temp = Path(handle.name)
            try:
                with urlopen(url, timeout=120) as response:
                    copyfileobj(response, handle)
                handle.flush()
                if digest(temp) != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def sam_model():
    from mobile_sam import sam_model_registry
    return sam_model_registry["vit_t"](checkpoint=str(verified("mobile_sam.pt"))).eval()


def encode_selection(image):
    from mobile_sam import SamPredictor
    predictor = SamPredictor(sam_model())
    predictor.set_image(image, image_format="BGR")
    return predictor


def extract_mask(image, box=None, point=None):
    return decode_selection(encode_selection(image), box=box, point=point)


def decode_selection(predictor, box=None, point=None):
    import numpy as np
    if point is None:
        masks, scores, _ = predictor.predict(box=np.asarray(box), multimask_output=False)
        selected = 0
    else:
        masks, scores, _ = predictor.predict(point_coords=np.array([point]),
                                             point_labels=np.array([1]), multimask_output=True)
        areas = masks.mean(axis=(1, 2))
        valid = np.flatnonzero(masks[:, point[1], point[0]] & (areas < 0.98))
        if not len(valid):
            raise ValueError("No separate object found. Try the center of the object or draw a box.")
        selected = valid[np.argmax(scores[valid])]
    return masks[selected].astype(np.uint8) * 255, float(scores[selected])


@lru_cache(maxsize=2)
def depth_session(scene):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(verified(scene + ".onnx")), options, providers=["CPUExecutionProvider"])


def estimate_depth(image, scene):
    import cv2
    import numpy as np
    h, w = image.shape[:2]
    size = tuple(max(14, round(518 * axis / max(w, h) / 14) * 14) for axis in (w, h))
    rgb = cv2.resize(image[:, :, ::-1], size, interpolation=cv2.INTER_CUBIC) / 255.
    tensor = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)
    session = depth_session(scene)
    raw = session.run(None, {session.get_inputs()[0].name: tensor[None].astype("float32")})[0]
    return cv2.resize(raw.squeeze(), (w, h), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=1)
def lama_model():
    import torch
    return torch.jit.load(str(verified("big-lama.pt")), map_location="cpu").eval()


def removal_mask(mask):
    import cv2
    # Cover narrow boundary remnants around larger extractions before filling.
    _, _, object_width, object_height = cv2.boundingRect(mask)
    radius = max(2, min(12, round(.025*max(object_width, object_height))))
    diameter = 2*radius + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))


def clean_plate(image, mask):
    import cv2
    import numpy as np
    import torch
    h, w = mask.shape
    hole = removal_mask(mask)

    def tensor(array):
        padded = cv2.copyMakeBorder(array, 0, -h % 8, 0, -w % 8, cv2.BORDER_REPLICATE)
        return torch.from_numpy(padded.copy()).float() / 255.
    rgb = tensor(image[:, :, ::-1]).permute(2, 0, 1)[None]
    restored = lama_model()(rgb, tensor(hole)[None, None])[0, :, :h, :w]
    pixels = restored.permute(1, 2, 0).clamp(0, 1).mul(255).byte().numpy()[:, :, ::-1]
    return np.where(hole[:, :, None] > 0, pixels, image)


if __name__ == "__main__":
    install()
    print(f"Verified models in {MODEL_DIR}")
