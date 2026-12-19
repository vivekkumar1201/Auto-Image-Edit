"""Render full edits for the first four ReS tasks, using held-out weights."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluate import fold, predictions, read_case
from prepare import load_photo, names

from relocate import render_move
from scale_model import anchor
from studio_models import clean_plate


@torch.inference_mode()
def gallery(data, cache, results, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    models = json.loads((results / "weights.json").read_text())
    for name in names(data)[:4]:
        depth, annotated, sam, _, extent, _ = read_case(data, cache, name, False)
        target = anchor(extent)
        image = load_photo(data, name)
        panels = [image, load_photo(data, name[:-1] + str(3 - int(name[-1])))]
        for mode, mask in [("annotation", annotated), ("sam", sam)]:
            plate = clean_plate(image, mask)
            for method, scale, zt in predictions(depth, mask, target, models[str(fold(name))]):
                if method not in ("fixed", "combined") or (mode == "sam" and method == "fixed"):
                    continue
                edited = render_move(
                    image,
                    mask,
                    target,
                    depth=depth,
                    background=plate,
                    contact_depths=(zt, zt),
                    scale_override=scale,
                )[0]
                panels.append(edited)
        cv2.imwrite(str(output / (name + ".png")), np.hstack(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "cache", "results", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    gallery(args.data, args.cache, args.results, args.output)
