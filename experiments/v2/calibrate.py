"""Run GeoCalib (pinhole weights, v1.0 GitHub release) on every cached ReS source photo.

The photo is resized exactly as in data.load_photo (long side 384), so the ground line lives in the same pixel
frame as the cached depth. Output: JSON {case: {lam, cov, roll, pitch, f, sd_*}}. Inference input only: no labels.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data import load_photo
from geometry.horizon import geocalib_line


def main(root, cache, out):
    from geocalib import GeoCalib
    model = GeoCalib(weights="pinhole")
    res, t0 = {}, time.time()
    for f in sorted(cache.glob("*.npz")):
        rgb = load_photo(root, f.stem)[..., ::-1]
        with np.load(f) as z:
            assert z["depth"].shape == rgb.shape[:2], f.stem
        lam, cov, info = geocalib_line(rgb, model)
        res[f.stem] = dict(lam=lam.tolist(), cov=cov.tolist(), **info)
    out.write_text(json.dumps(res, indent=1))
    print(f"{len(res)} photos calibrated in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path); ap.add_argument("cache", type=Path); ap.add_argument("out", type=Path)
    a = ap.parse_args(); main(a.data, a.cache, a.out)
