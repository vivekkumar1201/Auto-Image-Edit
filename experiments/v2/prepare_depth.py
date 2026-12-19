"""Cache source-photo metric depth (Depth Anything V2 Small, outdoor ONNX) and the annotated source mask."""
import argparse
from pathlib import Path

import numpy as np

from data import annotation, load_photo, names
from studio_models import estimate_depth


def main(root, cache):
    cache.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names(root), 1):
        path = cache / (name + ".npz")
        if path.exists():
            continue
        photo = load_photo(root, name)
        mask = annotation(root, name, photo.shape[1::-1])
        depth = estimate_depth(photo, "outdoor")
        if not np.isfinite(depth).all() or depth.min() <= 0:
            raise ValueError(f"Invalid depth on {name}")
        np.savez(cache / (name + ".tmp.npz"), depth=depth, annotation=mask)
        (cache / (name + ".tmp.npz")).replace(path)
        if i % 25 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path); ap.add_argument("cache", type=Path)
    a = ap.parse_args(); main(a.data, a.cache)
