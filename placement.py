"""Resolve object support from local RGB-derived depth in the studio."""
import cv2
import numpy as np

from relocate import support_depth


class SurfaceChoice(ValueError):
    """The drop pixel does not determine a sufficiently consistent surface."""


def plane_at(depth, mask, point, target, radius):
    """Fit inverse axial depth near a visible point, then intersect the target ray."""
    h, w = depth.shape
    x, y = point
    x0, y0 = max(0, x-radius), max(0, y-radius)
    patch = depth[y0:min(h, y+radius+1), x0:min(w, x+radius+1)]
    valid = np.isfinite(patch) & (patch > 0) & (mask[y0:y0+patch.shape[0], x0:x0+patch.shape[1]] == 0)
    seed = depth[y, x]
    if not np.isfinite(seed) or seed <= 0 or mask[y, x]:
        return None
    # Restrict the fit to the connected, depth-consistent surface under the tap.
    valid &= (patch > seed/1.18) & (patch < seed*1.18)
    _, labels = cv2.connectedComponents(valid.astype(np.uint8), connectivity=8)
    ys, xs = np.where(labels == labels[y-y0, x-x0])
    if len(xs) < 12:
        return None
    design = np.column_stack([(xs+x0-x)/radius, (ys+y0-y)/radius, np.ones(len(xs))])
    inverse = 1.0/patch[ys,xs]
    coef, _, rank, _ = np.linalg.lstsq(design, inverse, rcond=None)
    if rank < 3 or np.quantile(abs(design@coef/inverse - 1), .9) > .05:
        return None
    prediction = coef @ [(target[0]-x)/radius, (target[1]-y)/radius, 1.]
    if prediction <= 0 or not 0.65 < prediction*seed < 1.55:
        return None
    return float(1./prediction)


def placement_geometry(depth, mask, target, reference=None):
    x, y, width, height = cv2.boundingRect(mask)
    source = (x+width//2, y+height-1)
    try:
        source_z = support_depth(depth, mask, *source)
    except ValueError as exc:
        # Cropped objects can touch the image border with no floor samples below.
        band = np.s_[max(y, source[1]-max(3, height//8)):source[1]+1, x:x+width]
        depths = depth[band]
        samples = depths[(mask[band] > 0) & np.isfinite(depths) & (depths > 0)]
        if len(samples) < 4 or np.percentile(samples, 90) > 1.25*np.percentile(samples, 10):
            raise ValueError("Source depth is unclear. Select a different object or refine its box.") from exc
        source_z = float(np.median(samples))
    tx, ty = target
    if tuple(target) == source:
        return source, source_z, source_z, "Original position"
    radius = max(4, min(16, round(min(depth.shape)/64)))
    if reference is not None:
        if np.hypot(reference[0]-tx, reference[1]-ty) > 8*radius:
            raise SurfaceChoice("Tap a visible part of the same surface closer to the drop point.")
        chosen = plane_at(depth, mask, reference, target, radius)
        if chosen is None:
            raise SurfaceChoice("Tap a clear patch of the intended surface near the destination.")
        return source, source_z, chosen, "Reference surface"
    try:
        local = support_depth(depth, mask, tx, ty)
    except ValueError as exc:
        raise SurfaceChoice("Depth at the drop is mixed or unavailable. Tap nearby visible support.") from exc
    for dx in (-2*radius, 2*radius):
        neighbor = (tx+dx, ty+2)
        if not (0 <= neighbor[0] < depth.shape[1] and neighbor[1] < depth.shape[0]):
            continue
        candidate = plane_at(depth, mask, neighbor, target, radius)
        if candidate and max(local,candidate)/min(local,candidate) > 1.25:
            raise SurfaceChoice("Different surfaces imply different sizes. Tap the intended surface near the drop.")
    return source, source_z, local, "Automatic support"
