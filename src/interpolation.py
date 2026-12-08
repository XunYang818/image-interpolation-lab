"""Interpolation algorithms for Experiment 2. True in a mask means unknown."""

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree


def linear_bounds(valid):
    """Closest valid coordinates at or on each side along the last axis."""
    n = valid.shape[-1]
    coords = np.arange(n, dtype=np.int32)
    left = np.maximum.accumulate(np.where(valid, coords, -1), axis=-1)
    right = np.minimum.accumulate(np.where(valid, coords, n)[..., ::-1], axis=-1)[..., ::-1]
    return left, right


def lerp(v0, v1, p, p0, p1):
    """Interpolate with coinciding-endpoint handling."""
    t = np.divide(p - p0, p1 - p0, out=np.zeros_like(p, dtype=float), where=p1 != p0)
    return (1.0 - t[..., None]) * v0 + t[..., None] * v1


def bilinear_resize(img, new_h, new_w):
    """NumPy bilinear resize on a complete grid, with aligned corner pixels."""
    if new_h < 1 or new_w < 1 or img.ndim not in (2, 3) or not all(img.shape):
        raise ValueError("Expected a nonempty HxW[ xC] image and positive output size")
    gray = img.ndim == 2
    src = img[..., None] if gray else img
    h, w = src.shape[:2]
    ys = np.linspace(0, h - 1, new_h)
    xs = np.linspace(0, w - 1, new_w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    ty = (ys - y0)[:, None, None]
    tx = (xs - x0)[None, :, None]
    top = (1 - tx) * src[y0[:, None], x0] + tx * src[y0[:, None], x1]
    bottom = (1 - tx) * src[y1[:, None], x0] + tx * src[y1[:, None], x1]
    out = (1 - ty) * top + ty * bottom
    return out[..., 0] if gray else out


def _common_columns(known, top, bottom, x, radius=12):
    """Find nearest common left and right support of two rows within radius."""
    w = known.shape[1]
    left = np.full(x.shape, -1, dtype=np.int32)
    right = np.full(x.shape, w, dtype=np.int32)
    for steps in range(radius + 1):
        trial = (x - steps).clip(0, w - 1)
        hit = (left == -1) & (x >= steps) & known[top, trial] & known[bottom, trial]
        left[hit] = trial[hit]
        trial = (x + steps).clip(0, w - 1)
        hit = (right == w) & (x + steps < w) & known[top, trial] & known[bottom, trial]
        right[hit] = trial[hit]
        if np.all(left >= 0) and np.all(right < w):
            break
    return left, right


def _bilinear_missing(image, known, queries, nearest):
    """Bilinear rectangles where available; separable sparse and edge fallbacks."""
    h, w = known.shape
    y, x = queries.T
    x0, x1 = linear_bounds(known)
    horizontal = (x0 >= 0) & (x1 < w)
    y0, y1 = (a.T for a in linear_bounds(horizontal.T))
    top = np.where(y > 0, y0[np.maximum(y - 1, 0), x], -1)
    bottom = np.where(y + 1 < h, y1[np.minimum(y + 1, h - 1), x], h)
    out = nearest.copy()

    # A same-row or same-column bracket gives the 1-D edge cases.
    ok = horizontal[y, x]
    rows, columns = y[ok], x[ok]
    lo, hi = x0[rows, columns], x1[rows, columns]
    out[ok] = lerp(image[rows, lo], image[rows, hi], columns, lo, hi)
    v0, v1 = (a.T for a in linear_bounds(known.T))
    ok = ~ok & (v0[y, x] >= 0) & (v1[y, x] < h)
    rows, columns = y[ok], x[ok]
    lo, hi = v0[rows, columns], v1[rows, columns]
    out[ok] = lerp(image[lo, columns], image[hi, columns], rows, lo, hi)

    # Interpolate horizontally on two supporting rows, then vertically.
    # Prefer common columns (a rectangle); across sparse masks, each row may
    # have its own two valid endpoints. No input ever comes from a masked pixel.
    ok = (top >= 0) & (bottom < h)
    rows, columns = y[ok], x[ok]
    up, down = top[ok], bottom[ok]
    left, right = _common_columns(known, up, down, columns)
    rectangle = (left >= 0) & (right < w)
    ul = np.where(rectangle, left, x0[up, columns])
    ur = np.where(rectangle, right, x1[up, columns])
    dl = np.where(rectangle, left, x0[down, columns])
    dr = np.where(rectangle, right, x1[down, columns])
    a = lerp(image[up, ul], image[up, ur], columns, ul, ur)
    b = lerp(image[down, dl], image[down, dr], columns, dl, dr)
    out[ok] = lerp(a, b, rows, up, down)
    return out


def restore(image, mask, neighbors=12, batch_size=8192):
    """Produce three uint8 restorations while preserving every known pixel."""
    if image.ndim != 3 or image.shape[:2] != mask.shape or image.dtype != np.uint8:
        raise ValueError("Expected uint8 HxWxC image with an HxW mask")
    if neighbors < 1 or batch_size < 1:
        raise ValueError("Neighbors and batch size must be positive")
    mask = np.asarray(mask, dtype=bool)
    known = ~mask
    if not known.any():
        raise ValueError("No known pixels remain")
    names = ("nearest", "bilinear", "rbf")
    out = {name: image.copy() for name in names}
    if not mask.any():
        return out
    observed = np.argwhere(known)
    queries = np.argwhere(mask)
    values = image[known].astype(np.float64)
    tree = cKDTree(observed)
    _, indices = tree.query(queries, k=1)
    nearest = values[indices]
    out["nearest"][mask] = nearest.astype(np.uint8)
    bilinear = _bilinear_missing(image, known, queries, nearest)
    out["bilinear"][mask] = np.clip(np.rint(bilinear), 0, 255).astype(np.uint8)

    # A linear radial basis phi(r)=r with a constant polynomial. Solve a
    # bounded local system for each neighborhood, rather than a dense global
    # N x N system. Degree zero also permits collinear local supports.
    rbf = RBFInterpolator(observed, values, neighbors=min(neighbors, len(observed)),
                          kernel="linear", degree=0)
    pixels = np.empty_like(nearest)
    for start in range(0, len(queries), batch_size):
        batch = slice(start, start + batch_size)
        pixels[batch] = rbf(queries[batch])
    out["rbf"][mask] = np.clip(np.rint(pixels), 0, 255).astype(np.uint8)
    return out


def scores(original, restored):
    """RGB mean SSIM, and Euclidean L2 norm over all RGB values (range 0–255)."""
    if original.shape != restored.shape or original.ndim != 3:
        raise ValueError("Expected matched RGB images")
    x, y = original.astype(np.float64), restored.astype(np.float64)
    l2 = float(np.linalg.norm((x - y).ravel()))
    win = min(7, x.shape[0], x.shape[1])
    win -= (win + 1) % 2  # Largest odd window at most 7.
    size = (win, win, 1)
    ux, uy = uniform_filter(x, size), uniform_filter(y, size)
    count = win * win
    correction = count / (count - 1) if count > 1 else 1.0
    vx = correction * (uniform_filter(x * x, size) - ux * ux)
    vy = correction * (uniform_filter(y * y, size) - uy * uy)
    vxy = correction * (uniform_filter(x * y, size) - ux * uy)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim_map = ((2 * ux * uy + c1) * (2 * vxy + c2)
                / ((ux * ux + uy * uy + c1) * (vx + vy + c2)))
    pad = win // 2
    if pad:
        ssim_map = ssim_map[pad:-pad, pad:-pad, :]
    return float(ssim_map.mean().clip(-1, 1)), l2
