"""Deterministic counterexamples for the 7-by-4 support sampler."""
import numpy as np
from relocate import support_depth

FLOOR = 6.0
NEAR = 3.0
SOURCE = 9.0


def fixtures():
    floor = np.full((51, 51), FLOOR)
    yield "Bare floor", floor, FLOOR
    # All 28 contact samples are covered, while neighboring floor is visible.
    small = floor.copy()
    small[26:30, 22:29] = NEAR
    yield "Narrow obstruction; floor intended", small, FLOOR
    yield "Small platform; platform intended", small, NEAR
    wide = floor.copy()
    wide[9:43, 8:43] = NEAR
    yield "Wide obstruction; floor intended", wide, FLOOR
    mixed = floor.copy()
    mixed[26:30, 22:25] = NEAR
    yield "Mixed contact; floor intended", mixed, FLOOR


def compare():
    for label, depth, intended in fixtures():
        mask = np.zeros(depth.shape, np.uint8)
        try:
            local = support_depth(depth, mask, 25, 25)
        except ValueError:
            local = None
        # Independent side bands on the same image rows as the contact patch.
        sides = np.concatenate([depth[26:30, 12:20], depth[26:30, 31:39]], axis=1)
        context = np.median(sides)
        gated = local if local and max(local, context) / min(local, context) <= 1.25 else None
        values = []
        for z in (local, context, gated):
            values.append("ASK" if z is None else f"{SOURCE/z:.2f}x ({100*abs(intended/z-1):.0f}%)")
        print(f"{label:38} | " + " | ".join(values))


if __name__ == "__main__":
    compare()
