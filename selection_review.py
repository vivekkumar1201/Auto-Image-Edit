"""Optional box refinement after a point selection. The SAM quality score is uncalibrated."""

import math

REVIEW_THRESHOLD = 0.80


def suggest_box(score):
    return not math.isfinite(score) or score < REVIEW_THRESHOLD
