"""Cache source-only inference. The destination annotation is loaded only by scoring."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from studio_models import estimate_depth, extract_mask


def load_photo(root, name):
    photo = cv2.imread(
        str(root / (name + ".jpg")), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    h, w = photo.shape[:2]
    size = tuple(round(v * 384 / max(w, h)) for v in (w, h))
    return cv2.resize(photo, size, interpolation=cv2.INTER_AREA)


def annotation(root, name, size):
    mask = cv2.imread(str(root / (name + "_mask.png")), cv2.IMREAD_GRAYSCALE)
    return cv2.resize((mask > 127).astype("uint8") * 255, size, interpolation=cv2.INTER_NEAREST)


def names(root):
    return list(json.loads((root / "ReS_dataset.json").read_text()))


@torch.inference_mode()
def prepare(root, cache):
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    cache.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names(root), 1):
        path = cache / (name + ".npz")
        if path.exists():
            continue
        photo = load_photo(root, name)
        mask = annotation(root, name, photo.shape[1::-1])
        point = cv2.minMaxLoc(cv2.distanceTransform(mask, cv2.DIST_L2, 5))[3]
        sam, _ = extract_mask(photo, point=point)
        depth = estimate_depth(photo, "outdoor")
        if not np.isfinite(depth).all() or depth.min() <= 0 or not sam.any() or sam.all():
            raise ValueError(f"Invalid inference on {name}")
        temp = cache / (name + ".tmp.npz")
        np.savez(temp, depth=depth, sam=sam, annotation=mask, point=point)
        temp.replace(path)
        if i % 20 == 0:
            print(i, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.cache)
