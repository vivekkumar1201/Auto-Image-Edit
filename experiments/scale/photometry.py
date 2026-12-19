"""Score saved edits on identical regions for each method, using annotated visible masks."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from evaluate import write
from prepare import annotation, load_photo


def error(output, reference, region):
    residual = output[region].astype(np.float64) - reference[region]
    return dict(
        pixels=int(region.sum()),
        sse=int((residual**2).sum()),
        sae=int(np.abs(residual).sum()),
        changed=int(np.any(residual, axis=1).sum()),
    )


def evaluate(data, renders, results):
    cases = list(json.loads((data / "ReS_dataset.json").read_text()))
    rows = []
    for name in cases:
        other = name[:-1] + str(3 - int(name[-1]))
        source, target = load_photo(data, name), load_photo(data, other)
        if target.shape != source.shape:
            raise ValueError(f"Inconsistent pair dimensions for {name}")
        size = source.shape[1::-1]
        start, end = annotation(data, name, size) > 0, annotation(data, other, size) > 0
        images = {"unchanged": source}
        for selection in ("annotation", "sam"):
            for method in ("fixed", "combined"):
                key = selection + "_" + method
                path = renders / f"{name}_{key}.png"
                image = cv2.imread(str(path))
                if image is None or image.shape != source.shape:
                    raise ValueError(f"Missing or mismatched image {path}")
                images[key] = image
        for region, area, reference in [
            ("background", ~(start | end), source),
            ("vacated", start & ~end, target),
        ]:
            if not area.any():
                continue
            for key, image in images.items():
                rows.append(
                    dict(case=name, method=key, region=region, **error(image, reference, area))
                )
    write(results / "rgb_errors.csv", rows)
    summaries = []
    for region, key in dict.fromkeys((r["region"], r["method"]) for r in rows):
        group = [r for r in rows if (r["region"], r["method"]) == (region, key)]
        pixels = sum(r["pixels"] for r in group)
        mse = sum(r["sse"] for r in group) / (3 * pixels)
        summaries.append(
            dict(
                region=region,
                method=key,
                n=len(group),
                pixels=pixels,
                psnr_db=10 * math.log10(255**2 / mse) if mse else math.inf,
                mae=sum(r["sae"] for r in group) / (3 * pixels),
                changed_pct=100 * sum(r["changed"] for r in group) / pixels,
            )
        )
    write(results / "rgb_summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "renders", "results"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    evaluate(args.data, args.renders, args.results)
