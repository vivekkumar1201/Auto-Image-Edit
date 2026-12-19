"""Content-addressed cache for per-photo network outputs (depth, segmentation embedding, horizon)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path.home() / ".cache" / "relocation-studio" / "v2"


def key(image, *parts):
    h = hashlib.sha256(np.ascontiguousarray(image).tobytes())
    h.update(repr(image.shape).encode())
    for p in parts:
        h.update(str(p).encode())
    return h.hexdigest()[:32]


class Cache:
    def __init__(self, root=ROOT, enabled=True):
        self.root, self.enabled = Path(root), enabled

    def get(self, kind, k):
        p = self.root / kind / (k + ".npz")
        if not self.enabled or not p.exists():
            return None
        with np.load(p) as z:
            return {n: z[n] for n in z.files}

    def put(self, kind, k, **arrays):
        if not self.enabled:
            return
        d = self.root / kind; d.mkdir(parents=True, exist_ok=True)
        tmp = d / (k + ".tmp.npz")
        np.savez(tmp, **arrays); tmp.replace(d / (k + ".npz"))
