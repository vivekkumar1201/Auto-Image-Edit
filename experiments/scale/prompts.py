"""Decode simulated source prompts with one MobileSAM image embedding per task."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from prepare import load_photo, names

from studio_models import decode_selection, encode_selection


def padded_box(mask, fraction):
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        raise ValueError("Empty annotation")
    dx, dy = round(fraction * w), round(fraction * h)
    return [
        max(0, x - dx),
        max(0, y - dy),
        min(mask.shape[1] - 1, x + w - 1 + dx),
        min(mask.shape[0] - 1, y + h - 1 + dy),
    ]


@torch.inference_mode()
def prepare(data, cache, output):
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    output.mkdir(exist_ok=True, parents=True)
    for i, name in enumerate(names(data), 1):
        path = output / (name + ".npz")
        if path.exists():
            continue
        with np.load(cache / (name + ".npz")) as sample:
            predictor = encode_selection(load_photo(data, name))
            mask, score = decode_selection(predictor, point=sample["point"].tolist())
            if not np.array_equal(mask, sample["sam"]):
                raise ValueError("Click replay mismatch for " + name)
            values = dict(point_score=score)
            for padding in (0, 10, 25):
                box = padded_box(sample["annotation"], padding / 100)
                predicted, _ = decode_selection(predictor, box=box)
                if not predicted.any() or predicted.all():
                    raise ValueError(f"Invalid box selection {name} {padding}")
                values["box" + str(padding)] = predicted
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **values)
            temp.replace(path)
        if i % 10 == 0 or i == 162:
            print(i, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cache", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.data, args.cache, args.output)
