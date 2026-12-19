"""Run RGB inference on the primary protocol and check edit locality and visibility."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluate import fold, predictions, read_case, write
from prepare import load_photo, names

from relocate import render_move
from scale_model import anchor
from studio_models import clean_plate, removal_mask


@torch.inference_mode()
def audit(data, cache, results, output):
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    weights = json.loads((results / "weights.json").read_text())
    with (results / "moves.csv").open() as stream:
        scores = {(r["case"], r["mask"], r["method"]): r for r in csv.DictReader(stream)}
    rows = []
    if output:
        output.mkdir(exist_ok=True, parents=True)
    for index, name in enumerate(names(data), 1):
        image = load_photo(data, name)
        depth, annotation, sam, truth, extent, _ = read_case(data, cache, name, False)
        target = anchor(extent)
        for mode, mask in [("sam", sam), ("annotation", annotation)]:
            plate = clean_plate(image, mask)
            hole = removal_mask(mask) > 0
            for method, scale, zt in predictions(depth, mask, target, weights[str(fold(name))]):
                if scale is None:
                    continue
                result, _, _, alpha, _ = render_move(
                    image,
                    mask,
                    target,
                    depth=depth,
                    background=plate,
                    contact_depths=(zt, zt),
                    scale_override=scale,
                )
                visible = alpha > 0.5
                iou = np.logical_and(visible, truth).sum() / np.logical_or(visible, truth).sum()
                expected = scores[name, mode, method]
                if iou != float(expected["iou"]) or scale != float(expected["scale"]):
                    raise ValueError(f"Geometry mismatch for {name} {mode} {method}")
                outside = ~hole & (alpha == 0)
                changed = np.any(image != result, axis=2)
                unedited_source = np.count_nonzero(outside & (annotation > 0))
                rows.append(
                    dict(
                        case=name,
                        mask=mode,
                        method=method,
                        iou=iou,
                        outside_pixels=int(outside.sum()),
                        changed_outside=int((changed & outside).sum()),
                        untouched_source_fraction=unedited_source / np.count_nonzero(annotation),
                    )
                )
                if output and method in ("fixed", "combined"):
                    path = output / f"{name}_{mode}_{method}.png"
                    if not cv2.imwrite(str(path), result):
                        raise IOError(path)
        if index % 10 == 0:
            print(index, len(rows), flush=True)
    if len(rows) != sum(bool(row["scale"]) for row in scores.values()):
        raise ValueError("Incomplete RGB edit set")
    write(results / "render_audit.csv", rows)
    print(
        len(rows),
        "completed edits, pixels changed outside edit region:",
        sum(r["changed_outside"] for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cache", "results"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--output", type=Path, help="Save fixed and calibrated RGB images locally")
    args = parser.parse_args()
    audit(args.data, args.cache, args.results, args.output)
