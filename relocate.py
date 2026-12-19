"""Move a masked object between two contact points in a fixed camera."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def segment(image, box):
    x, y, w, h = box
    height, width = image.shape[:2]
    if (min(x, y) < 0 or min(w, h) < 2 or x+w > width or y+h > height
            or w*h == width*height):
        raise ValueError("Provide an interior bounding box with some background outside")
    labels = np.zeros((height, width), np.uint8)
    cv2.grabCut(image, labels, tuple(box), None, None, 5, cv2.GC_INIT_WITH_RECT)
    return (labels % 2) * 255


def support_depth(depth, removed, x, y):
    # Sample the visible surface immediately below contact, excluding the object.
    patch = np.s_[y+1:y+5, max(0, x-3):x+4]
    values = depth[patch]
    samples = values[(removed[patch] == 0) & np.isfinite(values) & (values > 0)]
    if samples.size < 4 or np.percentile(samples, 90) > 1.25*np.percentile(samples, 10):
        raise ValueError("Ambiguous support depth. Choose a point on an unobstructed support surface")
    return float(np.median(samples))


def render_move(image, mask, target, *, horizon=None, depth=None, background=None, contact_depths=None,
                scale_override=None):
    height, width = image.shape[:2]
    if mask.shape != (height, width) or not mask.any() or mask.all():
        raise ValueError("Supply a nonempty object mask with visible background at image resolution")
    tx, ty = target
    if not (0 <= tx < width and 0 <= ty < height):
        raise ValueError("Target is outside the image")
    x, y, w, h = cv2.boundingRect(mask)
    sx, sy = x + w//2, y+h-1
    if (depth is None) == (horizon is None):
        raise ValueError("Choose either a horizon or a depth map")
    if depth is not None:
        if depth.shape != mask.shape:
            raise ValueError("Depth must match image height and width")
        if contact_depths is None:
            source_z = support_depth(depth, mask, sx, sy)
            target_z = support_depth(depth, mask, tx, ty)
        else:
            source_z, target_z = contact_depths
            if not np.isfinite(contact_depths).all() or min(contact_depths) <= 0:
                raise ValueError("Contact depths must be finite and positive")
        scale = source_z / target_z
    else:
        if not np.isfinite(horizon) or min(sy, ty) <= horizon:
            raise ValueError("Both contacts must lie below the horizon")
        scale = (ty-horizon)/(sy-horizon)
    if scale_override is not None:
        if not np.isfinite(scale_override) or scale_override <= 0:
            raise ValueError("Scale must be finite and positive")
        scale = scale_override
    same_position = (sx, sy) == (tx, ty) and scale == 1

    transform = np.array([[scale, 0, tx-scale*sx], [0, scale, ty-scale*sy]])
    if background is None:
        background = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
    alpha = mask.astype(np.float32) / 255
    # Warp premultiplied colors to avoid leaking background into resized edges.
    rgba = np.dstack((image * alpha[:, :, None], alpha))
    warped = cv2.warpAffine(rgba, transform, (width, height))
    footprint = warped[:, :, 3].copy()
    if depth is not None and not same_position:
        # Approximate the object as a billboard at its support depth.
        nearer = (depth > 0) & (depth < 0.95*target_z) & (mask == 0)
        warped[nearer] = 0
    result = warped[:, :, :3] + background * (1 - warped[:, :, 3:])
    output = image.copy() if same_position else np.clip(np.rint(result), 0, 255).astype(np.uint8)
    return output, scale, footprint, warped[:, :, 3], (sx, sy)


def move(image, mask, target, *, horizon=None, depth=None):
    output, scale, *_ = render_move(image, mask, target, horizon=horizon, depth=depth)
    return output, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--mask", type=Path)
    selection.add_argument("--box", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    geometry = parser.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--horizon", type=float)
    geometry.add_argument("--depth", type=Path)
    parser.add_argument("--target", nargs=2, required=True, type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        parser.error("Cannot read photo")
    try:
        if args.mask:
            mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            if mask is None:
                parser.error("Cannot read mask")
        else:
            mask = segment(image, args.box)
        depth = np.load(args.depth, allow_pickle=False) if args.depth else None
        result, scale = move(image, mask, args.target, horizon=args.horizon, depth=depth)
        if not cv2.imwrite(str(args.output), result):
            parser.error("Cannot save output")
    except (ValueError, OSError, cv2.error) as error:
        parser.error(str(error))
    print(f"Scale {scale:.3f}x")


if __name__ == "__main__":
    main()
