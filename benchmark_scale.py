"""Reproduce the width-error table in paper/manuscript.md."""
import cv2
import numpy as np

from relocate import move


def measure_moves():
    distances = (2, 3, 4, 6, 8)
    errors = []
    for source in distances:
        mask = np.zeros((240, 480), np.uint8)
        contact = 24 + 384 // source
        radius = 48 // source
        cv2.circle(mask, (90, contact - radius), radius, 255, -1)
        image = np.full((240, 480, 3), 60, np.uint8)
        image[mask > 0] = (10, 100, 240)
        for target in distances:
            if source == target:
                continue
            anchor = (320, 24 + 384 // target)
            depth = np.where(np.indices(mask.shape)[1] < 200, source, target)
            row = [100 * abs(target / source - 1)]
            for geometry in (dict(horizon=24), dict(depth=depth),
                             dict(horizon=34), dict(horizon=14)):
                result, _ = move(image, mask, anchor, **geometry)
                columns = np.where(result[:, 200:, 2] > 150)[1]
                width = np.ptp(columns)
                row.append(100 * abs(width / (96 / target) - 1))
            errors.append(row)
    return np.asarray(errors)


if __name__ == "__main__":
    errors = measure_moves()
    print("condition          mean (%)    max (%)")
    for name, column in zip(("fixed", "true horizon", "given depth",
                             "horizon +10", "horizon -10"), errors.T):
        print(f"{name:18} {column.mean():8.4f} {column.max():10.4f}")
