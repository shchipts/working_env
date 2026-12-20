"""Choose splits by grid changes and endpoint support."""

import itertools

import numpy as np

from .structural import evidence, runs


def candidates(rgb, c):
    grid, hits, bars, ends, density = evidence(rgb)
    w = len(grid)
    result = []
    m = c["min_width"]

    def add(a, b, method, score, primary):
        if primary or c["alternatives"]:
            result.append((int(a), int(b), method, float(score), primary))

    def fallback(a, b):
        width = c["fallback_width"]
        while b - a > width:
            add(a, a + width, "fallback", 0.22, False)
            a += width - c["fallback_overlap"]
        add(max(0, a), b, "fallback", 0.22, False)

    for left, right in runs(grid):
        if right - left < min(60, w):
            continue
        peaks = [x for x, t, v in bars if left - 12 <= x <= right + 12]
        l = min([left, *peaks])
        r = max([right, *[x + 1 for x in peaks]])
        points = [(l, 0)]
        for x, t, v in bars:
            if min(x - l, r - x) < m * 0.72:
                continue
            a = np.array([p for p in peaks if x - 145 <= p <= x])
            b = np.array([p for p in peaks if x <= p <= x + 145])
            ratio = 1
            if min(len(a), len(b)) >= 3:
                u, z = np.median(np.diff(a)), np.median(np.diff(b))
                ratio = max(u, z) / min(u, z)
            endpoint = min(1.0, ends[x] / max(1, hits[x]))
            strength = (
                0.4 * min(1, t / 3) * v + 0.49 * min(1, ratio - 1) + 0.52 * endpoint
            )
            if strength >= 0.45 and (t >= 3 or endpoint > 0.65):
                points.append((x, strength))
        points.append((r, 0))
        # Maximize boundary support, penalizing very narrow or wide crops.
        best = [(0, [l])]
        for j, (x, s) in enumerate(points[1:], 1):
            choices = []
            for k, (y, _) in enumerate(points[:j]):
                span = x - y
                cost = 2 * max(0, 1 - span / m) + max(
                    0, span / c["preferred_width"] - 1
                )
                choices.append(
                    (best[k][0] + s - (0.69 if x != r else 0) - cost, best[k][1] + [x])
                )
            best.append(max(choices))
        cuts = best[-1][1]
        for a, b in itertools.pairwise(cuts):
            # Weak or borderless bands remain eligible on horizontal evidence.
            strong = np.median(hits[a:b]) >= max(3, len(rgb) / 180)
            score = (
                0.45
                + 0.25 * strong
                + 0.15 * (sum(a <= x < b for x in peaks) >= 3)
                + 0.1 * (b - a >= m)
            )
            # Downweight dense texture with little vertical ruling. Never veto
            # a filled chart using color or texture alone.
            if np.median(density[a:b]) > 0.38 and sum(a <= x < b for x in peaks) < 3:
                score -= 0.14
            if b - a > c["preferred_width"] * 1.25:
                fallback(a, b)
                continue
            add(a, b, "grid", score, score >= 0.75 and (b - a >= m or strong))
            inner = [(s, x) for x, s in points if a + m <= x <= b - m and s >= 0.52]
            if inner:
                s, x = max(inner)
                add(a, x, "split", s, False)
                add(x, b, "split", s, False)
        for a, x, b in zip(cuts, cuts[1:], cuts[2:]):
            if b - a <= c["preferred_width"] and dict(points)[x] < 0.79:
                add(a, b, "merged", 0.48, False)
    # Recover ink-bearing portions with too little grid support.
    rest = maximum_ink(density)
    for a, b, *_ in result:
        rest[a:b] = False
    for a, b in runs(rest):
        if b - a >= min(w, m):
            fallback(a, b)
    return result


def maximum_ink(density):
    from scipy.ndimage import maximum_filter1d

    return maximum_filter1d(density > 0.01, 51)
