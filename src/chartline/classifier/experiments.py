"""Validation experiments and reusable candidate scoring for a single well."""

from collections import defaultdict

import numpy as np

from .training import probabilities

GRID = (0.25, 0.30, 0.35, 0.40, 0.45)


def _cost(a, b):
    """Reject ambiguous appearance or poor continuity at a window boundary."""
    f, g = a["features"], b["features"]
    if any(f[k] != g[k] for k in ("is_solid", "is_dashed", "is_dotted")):
        return np.inf
    rgb = max(abs(f[k] - g[k]) for k in ("red", "green", "blue"))
    width = abs(f["thickness_px"] - g["thickness_px"])
    x, y = a["points"][-1]
    u, v = b["points"][0]
    if rgb > 48 or width > 1.5 or not 0 <= v - y <= 64 or abs(x - u) > 48:
        return np.inf
    return (rgb / 48 + width / 1.5 + abs(x - u) / 48) / 3


def _unique(cost):
    """Return confident best columns, rejecting close runners-up."""
    for i, row in enumerate(cost):
        j = row.argmin()
        if row[j] <= 0.5 and (
            len(row) == 1 or np.partition(row, 1)[1] - row[j] >= 0.15
        ):
            yield i, j


def matched_chains(candidates):
    """CB-13. Only mutual one-to-one matches form chains. Keep geometry intact."""
    groups = defaultdict(list)
    for i, c in enumerate(candidates):
        f = c["features"]
        if (
            f["row_coverage"] >= 0.5
            and f["mask_confidence"] >= 0.5
            and not f["is_unknown"]
            and f["thickness_px"] > 0
        ):
            groups[c["track_id"], c["y_start"]].append(i)
    links = {}
    for (track, y), left in groups.items():
        right = groups.get((track, y + 1600))
        if not right:
            continue
        cost = np.array(
            [[_cost(candidates[i], candidates[j]) for j in right] for i in left]
        )
        reverse = dict(_unique(cost.T))
        for i, j in _unique(cost):
            if reverse.get(j) == i:
                links[left[i]] = right[j]
    for start in links.keys() - set(links.values()):
        chain = [start]
        while chain[-1] in links:
            chain.append(links[chain[-1]])
        if len(chain) >= 3:
            yield chain


def smooth(candidates, scores):
    """Standard CB-13 median smoothing."""
    adjusted = np.array(scores, dtype=float, copy=True)
    for chain in matched_chains(candidates):
        p = adjusted[chain]
        adjusted[chain] = 0.5 * (p + np.median(p))
    return adjusted


def experiment_scores(models, candidates):
    p = probabilities(models["CB-1"], candidates)
    return {
        "CB-7": 0.5 * (p + probabilities(models["CB-2"], candidates)),
        "CB-8": probabilities(models["CB-8"], candidates),
        "CB-13": smooth(candidates, p),
    }, p
