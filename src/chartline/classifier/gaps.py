"""RC-1. Bridge internal gaps only, after candidate scoring."""

from math import hypot


def _slope(points, start, step):
    x, y = points[start]
    for j in range(start + step, len(points) if step > 0 else -1, step):
        if points[j] is None:
            break
        u, v = points[j]
        if (v - y) * step <= 0:
            return None
        if abs(v - y) >= 6:
            return (u - x) / (v - y)
    return None


def repair(candidate, max_gap=32):
    """Removing a null makes the metric interpolate the segment in source pixels."""
    points = candidate["points"]
    joined = set()
    length = 0.0
    for j, p in enumerate(points):
        if p is not None or j == 0 or j + 1 == len(points):
            continue
        if points[j - 1] is None or points[j + 1] is None:
            continue
        x, y = points[j - 1]
        u, v = points[j + 1]
        dy, dx = v - y, u - x
        if not (1 <= dy - 1 <= max_gap and abs(dx) <= min(32, dy + 4)):
            continue
        left, right = _slope(points, j - 1, -1), _slope(points, j + 1, 1)
        if left is None or right is None:
            continue
        if max(abs(dx - left * dy), abs(dx - right * dy)) <= 4:
            joined.add(j)
            length += hypot(dx, dy)
    if not joined:
        return candidate, 0, 0.0
    features = {
        **candidate["features"],
        "length_px": candidate["features"]["length_px"] + length,
    }
    return (
        {
            **candidate,
            "points": [p for j, p in enumerate(points) if j not in joined],
            "features": features,
        },
        len(joined),
        length,
    )
