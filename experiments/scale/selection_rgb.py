"""Compare calibrated RGB edits with point, padded box and selective box prompts."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluate import read_case, write
from photometry import error
from prepare import load_photo, names

from relocate import render_move
from scale_model import anchor, measure
from studio_models import clean_plate, removal_mask


@torch.inference_mode()
def compare(data, cache, prompts, results, renders):
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with (results / "prompt_moves.csv").open() as f:
        scores = {(r["case"], r["prompt"]): r for r in csv.DictReader(f) if r["rule"] == "combined"}
    rows = []
    for index, name in enumerate(names(data), 1):
        depth, start, _, truth, extent, _ = read_case(data, cache, name, False)
        target = anchor(extent)
        image = load_photo(data, name)
        destination = load_photo(data, name[:-1] + str(3 - int(name[-1])))
        with np.load(prompts / (name + ".npz")) as saved:
            mask = saved["box10"]
        score = scores[name, "box10"]
        cues = measure(depth, anchor(mask), target)
        box, _, _, alpha, _ = render_move(
            image,
            mask,
            target,
            depth=depth,
            background=clean_plate(image, mask),
            contact_depths=(cues.source_z, cues.target_z),
            scale_override=float(score["scale"]),
        )
        outside = (removal_mask(mask) == 0) & (alpha == 0)
        assert np.array_equal(box[outside], image[outside])
        assert np.count_nonzero(outside & (start > 0)) / np.count_nonzero(start) == float(
            score["untouched"]
        )
        if not cv2.imwrite(str(renders / (name + "_box10_combined.png")), box):
            raise IOError(name)
        point = cv2.imread(str(renders / (name + "_sam_combined.png")))
        if point is None or point.shape != image.shape:
            raise ValueError("Run render_audit.py with --output first")
        review = box if int(score["review25"]) else point
        for prompt, photo in [("point", point), ("box10", box), ("review25", review)]:
            for region, area, reference in [
                ("background", (start == 0) & (truth == 0), image),
                ("vacated", (start > 0) & (truth == 0), destination),
            ]:
                rows.append(
                    dict(case=name, prompt=prompt, region=region, **error(photo, reference, area))
                )
        if index % 20 == 0:
            print(index, name, flush=True)
    write(results / "prompt_rgb_errors.csv", rows)
    summaries = []
    for prompt in ("point", "box10", "review25"):
        for region in ("background", "vacated"):
            group = [r for r in rows if r["prompt"] == prompt and r["region"] == region]
            pixels = sum(r["pixels"] for r in group)
            mse = sum(r["sse"] for r in group) / (3 * pixels)
            summaries.append(
                dict(
                    prompt=prompt,
                    region=region,
                    n=len(group),
                    pixels=pixels,
                    psnr_db=10 * math.log10(255**2 / mse) if mse else math.inf,
                    changed_pct=100 * sum(r["changed"] for r in group) / pixels,
                )
            )
    write(results / "prompt_rgb_summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cache", "prompts", "results", "renders"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    compare(args.data, args.cache, args.prompts, args.results, args.renders)
