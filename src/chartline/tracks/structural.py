"""Native-resolution evidence from printed grids, including borderless grids."""

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def lines(ink, axis, length):
    # Close small breaks before extracting long horizontal or vertical strokes.
    def filt(a, n, f):
        return f(a, n, axis=axis, mode="nearest")

    joined = filt(filt(ink, 5, maximum_filter1d), 5, minimum_filter1d)
    return filt(filt(joined, length, minimum_filter1d), length, maximum_filter1d)


def evidence(rgb):
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    h, w = gray.shape
    # Retain pale lines on old paper and suppress flat tinted fills.
    ink = (
        (gray < 228) & (gray.astype("i2") < np.percentile(gray[::8, ::8], 90) - 12)
    ).astype("u1")
    horizontal = lines(ink, 1, min(w, 65))
    vertical = lines(ink, 0, min(h, 81))
    density = ink.mean(0)
    # Reject solid interiors, count distinct horizontal strokes.
    hits = (horizontal[1:] > horizontal[:-1]).sum(0)
    hits = uniform_filter1d(hits.astype(float), min(w, 13))
    vp = vertical.mean(0)
    edges = np.abs(np.diff(horizontal.astype("i2"), axis=1)).sum(0)
    endpoints = maximum_filter1d(np.r_[0, edges], 9)
    bars = []
    for a, b in runs(vp > 0.38):
        if b - a <= 18:
            bars.append((int((a + b) // 2), int(b - a), float(vp[a:b].max())))
    # Bridge local gaps in grid evidence but retain depth columns.
    grid = (hits >= max(2, h / 230)) & (density < 0.86)
    grid = minimum_filter1d(maximum_filter1d(grid, 31), 31)
    return grid, hits, bars, endpoints, density
