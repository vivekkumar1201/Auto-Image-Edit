"""ReS loading for V2. load_photo/annotation/fold copy experiments/scale/prepare.py and evaluate.py
exactly (that module imports torch at import time). Equivalence is checked against released rows
by experiments/v2/check_cache.py."""
import json
from pathlib import Path

import cv2
import numpy as np


def load_photo(root, name):
    photo = cv2.imread(str(Path(root) / (name + ".jpg")), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    h, w = photo.shape[:2]
    size = tuple(round(v * 384 / max(w, h)) for v in (w, h))
    return cv2.resize(photo, size, interpolation=cv2.INTER_AREA)


def annotation(root, name, size):
    mask = cv2.imread(str(Path(root) / (name + "_mask.png")), cv2.IMREAD_GRAYSCALE)
    return cv2.resize((mask > 127).astype("uint8") * 255, size, interpolation=cv2.INTER_NEAREST)


def names(root):
    return list(json.loads((Path(root) / "ReS_dataset.json").read_text()))


def fold(name):
    return (int(name.split("_")[0][1:]) - 1) % 5


def destination(root, name, shape):
    """Return (visible destination mask, full extent) of the other photo of the pair, as evaluate.read_case."""
    pair, direction = name.split("_")
    other = f"{pair}_{3 - int(direction)}"
    truth = annotation(root, other, shape[::-1])
    full = Path(root) / (other + "_amodal.png")
    extent = truth
    if full.exists():
        m = cv2.imread(str(full), cv2.IMREAD_GRAYSCALE)
        extent = cv2.resize((m > 127).astype("uint8") * 255, shape[::-1], interpolation=cv2.INTER_NEAREST)
    return truth, extent, full.exists()


def width(mask):
    return cv2.boundingRect(mask)[2]
