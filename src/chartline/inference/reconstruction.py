"""Trace multiple monotone source-pixel trajectories per ChartLine query."""

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


def _runs(mask, threshold):
    """Horizontal runs, weighted centers, and peak probabilities."""
    y, x = np.divmod(np.flatnonzero(mask >= threshold), mask.shape[1])
    start = np.flatnonzero(np.r_[True, (np.diff(y) != 0) | (np.diff(x) != 1)])
    end = np.r_[start[1:], len(y)] - 1
    p = mask[y, x].astype(float)
    center = np.add.reduceat(p * x, start) / np.add.reduceat(p, start)
    return y[start], x[start], x[end], center, np.maximum.reduceat(p, start)


def _path(y, x, p, gap):
    """Viterbi over rows. Only ambiguous stretches need a search."""
    _, counts = np.unique(y, return_counts=True)
    # Offsets into the run array, in increasing row order.
    offsets = np.r_[0, counts.cumsum()]
    chosen = offsets[:-1].copy()
    ambiguous = np.flatnonzero(counts > 1)
    if not len(ambiguous):
        return chosen
    for block in np.split(ambiguous, np.flatnonzero(np.diff(ambiguous) > 1) + 1):
        first = max(0, block[0] - 1)
        last = min(len(chosen) - 1, block[-1] + 1)
        history = []
        prev = score = None
        for row in range(first, last + 1):
            a, b = offsets[row : row + 2]
            ids = np.arange(a, b)
            if b - a > 8:
                ids = ids[np.argpartition(-p[ids], 7)[:8]]
            cost = -np.log(p[ids])
            if prev is not None:
                dy = y[a] - y[offsets[row - 1]]
                # Cap jump cost to permit genuine discontinuities.
                delta = np.abs(x[ids, None] - x[prev])
                transitions = score + np.minimum(delta / (6 + 2 * dy), 3) * (
                    dy <= gap + 1
                )
                back = transitions.argmin(axis=1)
                cost += transitions[np.arange(len(ids)), back]
                history.append((ids, back))
            else:
                history.append((ids, None))
            prev, score = ids, cost
        j = score.argmin()
        for row, (ids, back) in reversed(list(enumerate(history, first))):
            chosen[row] = ids[j]
            if back is not None:
                j = back[j]
    return chosen


def _turns(y, l, r, x):
    """Collapse thick horizontal strokes to a single directed span."""
    wide = np.flatnonzero(r - l >= 10)
    if not len(wide):
        return np.column_stack((x, y))
    breaks = (
        (np.diff(y[wide]) != 1)
        | (np.abs(np.diff(l[wide])) > 4)
        | (np.abs(np.diff(r[wide])) > 4)
    )
    parts = []
    cursor = 0
    for group in np.split(wide, np.flatnonzero(breaks) + 1):
        a, b = group[0], group[-1] + 1
        left, right = l[group].min(), r[group].max()
        mid = y[group[len(group) // 2]]
        incoming = x[a - 1] if a else None
        outgoing = x[b] if b < len(x) else None
        # A fast diagonal creates wide runs that shift on each row.
        if (
            a
            and b < len(x)
            and len(group) == 1
            and min(r[a - 1] - l[a - 1], r[b] - l[b]) >= 10
            and (x[a] - incoming) * (outgoing - x[a]) > 0
        ):
            continue
        # A horizontal tick attached to a vertical line can be ignored.
        if (
            incoming is not None
            and outgoing is not None
            and abs(incoming - outgoing) < 5
        ):
            x[a:b] = (incoming + outgoing) / 2
            continue
        if (
            (incoming is not None and outgoing is not None and incoming > outgoing)
            or (
                incoming is None
                and outgoing is not None
                and outgoing < (left + right) / 2
            )
            or (
                outgoing is None
                and incoming is not None
                and incoming > (left + right) / 2
            )
        ):
            left, right = right, left
        parts.extend(
            [
                np.column_stack((x[cursor:a], y[cursor:a])),
                np.array([[left, mid], [right, mid]]),
            ]
        )
        cursor = b
    parts.append(np.column_stack((x[cursor:], y[cursor:])))
    return np.concatenate(parts)


def trajectories(
    mask, origin=(0, 0), *, max_paths=3, threshold=0.5, max_gap=12, epsilon=1.0
):
    """Yield integer paths with None separators, strongest first."""
    if not 0 < threshold <= 1 or max_gap < 0 or epsilon < 0:
        raise ValueError("Invalid reconstruction settings")
    if not 1 <= max_paths <= 3:
        raise ValueError("max_paths must be 1 to 3")
    if not mask.size or mask.max() < threshold:
        return
    y, l, r, x, p = _runs(mask, threshold)
    # A weaker branch can occupy the blank rows between dashes. Suppress
    # it only when bracketed by nearby, aligned high-confidence centers.
    strong = np.flatnonzero(p >= 0.9)
    if len(strong) and np.any(p < 0.9):
        j = np.searchsorted(y[strong], y)
        before = strong[np.maximum(j - 1, 0)]
        after = strong[np.minimum(j, len(strong) - 1)]
        skip = (
            (p < 0.9)
            & (np.bincount(y)[y] == 1)
            & (y[before] < y)
            & (y[after] > y)
            & (y[after] - y[before] <= max_gap + 1)
            & (np.abs(x[after] - x[before]) < 5)
            & (np.abs(x - x[before]) > 16)
        )
        y, l, r, x, p = (v[~skip] for v in (y, l, r, x, p))
    runs = y, l, r, x, p
    for branch in range(max_paths):
        y, l, r, x, p = runs
        if not len(y) or (branch and len(np.unique(y)) < 32):
            break
        ids = _path(y, x, p, max_gap)
        selected = tuple(v[ids] for v in runs)
        points = _trace(selected, origin, mask.shape[1], max_gap, epsilon)
        if points:
            yield points
        # Remove whole selected runs rather than erasing a fixed-radius tube.
        # This preserves close, distinct parallel strokes and the original masks.
        if len(ids) == len(y) or branch + 1 == max_paths:
            break
        keep = np.ones(len(y), bool)
        keep[ids] = False
        runs = tuple(v[keep] for v in runs)


def polyline(mask, origin=(0, 0), **options):
    """Single-path compatibility interface."""
    return next(trajectories(mask, origin, max_paths=1, **options), [])


def _trace(selected, origin, width, max_gap, epsilon):
    y, l, r, x, _ = selected
    dy = np.diff(y)
    # Measure unsupported horizontal distance, allowing connected steep strokes.
    dx = np.maximum(l[1:] - r[:-1], l[:-1] - r[1:])
    cuts = (
        np.flatnonzero(
            (dy > max_gap + 1) | (dx > np.minimum(12 + 3 * dy, width * 0.45))
        )
        + 1
    )
    curve = []
    for group in np.split(np.arange(len(y)), cuts):
        if len(group) < 2 and r[group[0]] - l[group[0]] < 48:
            continue
        points = _turns(y[group], l[group], r[group], x[group])
        pts = np.rint(points).astype(np.int32)
        if cv2 is not None and epsilon:
            pts = cv2.approxPolyDP(pts, epsilon, False).reshape(-1, 2)
        elif len(pts) > 2:
            pts = pts[np.r_[True, np.any(np.diff(pts, n=2, axis=0) != 0, axis=1), True]]
        # Metric samples [0,length) every pixel and appends the endpoint.
        if np.hypot(*np.diff(pts, axis=0).T).sum() <= 48:
            continue
        if curve:
            curve.append(None)
        curve.extend((pts + origin).tolist())
    return curve


def reconstruct(prediction, **options):
    """mask_index links candidates to masks, embeddings and pooled features."""
    l, t, _, _ = prediction["bbox"]
    for j, mask in enumerate(prediction["masks"]):
        for branch, points in enumerate(trajectories(mask, (l, t), **options)):
            yield {
                "image_id": prediction["image_id"],
                "track_id": prediction["track_id"],
                "y_start": prediction["y_start"],
                "query_id": int(prediction["query_ids"][j]),
                "mask_index": j,
                "branch": branch,
                "existence": float(prediction["existence"][j]),
                "points": points,
            }
