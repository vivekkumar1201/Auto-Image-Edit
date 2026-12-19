"""Two-cue regression of log apparent scale for the fixed-camera editor."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


def anchor(mask):
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        raise ValueError("Select an object before placing it.")
    return x + w // 2, y + h - 1


def endpoint_depth(depth, point):
    x, y = point
    patch = depth[y : y + 5, max(0, x - 3) : x + 4]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if not valid.size:
        raise ValueError("No valid depth near the selected point.")
    return float(np.median(valid))


@dataclass(frozen=True)
class Cues:
    source_z: float
    target_z: float
    vertical: float

    @property
    def features(self):
        return math.log(self.source_z / self.target_z), self.vertical

    def scale(self, coefficients):
        depth_weight, vertical_weight = coefficients
        ratio, shift = self.features
        return math.exp(depth_weight * ratio + vertical_weight * shift)


def measure(depth, source, target):
    return Cues(
        endpoint_depth(depth, source),
        endpoint_depth(depth, target),
        (target[1] - source[1]) / depth.shape[0],
    )
