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


def _column_windows(packed, rows, words, shifts):
    """Read aligned 64-bit windows from adjacent words of the packed mask."""
    valid_rows = rows.clip(0, len(packed) - 1)
    windows = (packed[valid_rows, words] >> shifts) | (packed[valid_rows, words + 1] << (64 - shifts))
    windows[(rows < 0) | (rows >= len(packed))] = 0
    return windows


def _rectangle_bounds(known, queries):
    """Find an enclosing known-corner rectangle with minimum width plus height."""
    h, w = known.shape
    row_radius, column_radius = 8, 31
    bounds = np.full((len(queries), 4), -1, dtype=np.int32)
    if h < 3 or w < 3:
        return bounds

    # Bit 31 of each aligned window is the query column. ANDing two rows
    # finds their shared known columns on both sides in a single operation.
    padded_width = ((w + 63) // 64 + 1) * 64
    padded = np.zeros((h, padded_width), dtype=bool)
    padded[:, column_radius:column_radius + w] = known
    packed = np.packbits(padded, axis=1, bitorder="little").view("<u8")
    side_bits = np.uint64((1 << column_radius) - 1)
    offsets = np.arange(1, row_radius + 1)[:, None]

    for start in range(0, len(queries), 8192):
        batch = slice(start, start + 8192)
        y, x = queries[batch].T
        words, shifts = np.divmod(x, 64)
        shifts = shifts.astype(np.uint64)
        above = _column_windows(packed, y - offsets, words, shifts)
        below = _column_windows(packed, y + offsets, words, shifts)
        best = np.full(x.shape, 2 * (row_radius + column_radius) + 1, dtype=np.int32)
        choices = bounds[batch]

        for span in range(2, 2 * row_radius + 1):
            # Even the narrowest rectangle with this height has width two.
            active = np.flatnonzero(best > span + 2)
            if not active.size:
                break
            for up in range(max(1, span - row_radius), min(row_radius, span - 1) + 1):
                down = span - up
                common = above[up - 1, active] & below[down - 1, active]
                left_bits = common & side_bits
                right_bits = (common >> (column_radius + 1)) & side_bits
                encloses = (left_bits != 0) & (right_bits != 0)
                candidates = active[encloses]
                left_bits, right_bits = left_bits[encloses], right_bits[encloses]
                # Highest left bit and lowest right bit are closest to x.
                left_distance = column_radius + 1 - np.frexp(left_bits)[1]
                right_distance = np.frexp(right_bits & (np.uint64(0) - right_bits))[1]
                size = span + left_distance + right_distance
                better = size < best[candidates]
                chosen = candidates[better]
                best[chosen] = size[better]
                choices[chosen, 0] = y[chosen] - up
                choices[chosen, 1] = y[chosen] + down
                choices[chosen, 2] = x[chosen] - left_distance[better]
                choices[chosen, 3] = x[chosen] + right_distance[better]
    return bounds


def _bilinear_missing(image, known, queries, nearest):
    """Bilinear rectangles where available; separable sparse and edge fallbacks."""
    out = nearest.copy()
    bounds = _rectangle_bounds(known, queries)
    rectangle = bounds[:, 0] >= 0
    rows, columns = queries[rectangle].T
    up, down, left, right = bounds[rectangle].T
    top_values = lerp(image[up, left], image[up, right], columns, left, right)
    bottom_values = lerp(image[down, left], image[down, right], columns, left, right)
    out[rectangle] = lerp(top_values, bottom_values, rows, up, down)
    remaining = ~rectangle
    if remaining.any():
        out[remaining] = _bilinear_fallback(image, known, queries[remaining], nearest[remaining])
    return out


def _bilinear_fallback(image, known, queries, nearest):
    """Interpolate on separate row brackets, a single axis, or the nearest pixel."""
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

    # Interpolate horizontally on each supporting row, then vertically.
    ok = (top >= 0) & (bottom < h)
    rows, columns = y[ok], x[ok]
    up, down = top[ok], bottom[ok]
    ul, ur = x0[up, columns], x1[up, columns]
    dl, dr = x0[down, columns], x1[down, columns]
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
