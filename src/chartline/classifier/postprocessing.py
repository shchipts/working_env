"""One deduplicated well at a time. No annotations or classifier dependencies."""

from collections import defaultdict

import numpy as np


def appearance(c):
    f = c["features"]
    if f["is_unknown"] or not f["thickness_px"] > 0:
        return None
    return tuple(f[k] for k in ("is_solid", "is_dashed", "is_dotted"))


def similar(a, b):
    f, g = a["features"], b["features"]
    return (
        appearance(a) is not None
        and appearance(a) == appearance(b)
        and abs(f["thickness_px"] - g["thickness_px"]) <= 1
        and all(abs(f[k] - g[k]) <= 32 for k in ("red", "green", "blue"))
    )


def fragments(candidates):
    """Append optional chains. Index lists identify their original components."""
    groups = defaultdict(list)
    for i, c in enumerate(candidates):
        groups[c["track_id"], c["y_start"]].append(i)
    forward, back = defaultdict(list), defaultdict(list)
    for ids in groups.values():
        for i in ids:
            a = candidates[i]
            x, y = a["points"][-1]
            for j in ids:
                b = candidates[j]
                u, v = b["points"][0]
                if (
                    i != j
                    and 0 < v - y <= 64
                    and abs(x - u) <= min(32, 8 + 0.5 * (v - y))
                    and similar(a, b)
                ):
                    forward[i].append(j)
                    back[j].append(i)
    links = {
        i: js[0] for i, js in forward.items() if len(js) == 1 and len(back[js[0]]) == 1
    }
    pool = list(candidates)
    chains = {}
    for start in sorted(links.keys() - set(links.values())):
        ids = [start]
        while ids[-1] in links:
            ids.append(links[ids[-1]])
        first = candidates[start]
        if not all(similar(first, candidates[j]) for j in ids):
            continue
        points = []
        for j in ids:
            if points:
                points.append(None)
            points.extend(candidates[j]["points"])
        length = sum(candidates[j]["features"]["length_px"] for j in ids)
        chains[len(pool)] = ids
        pool.append(
            {
                **first,
                "points": points,
                "features": {**first["features"], "length_px": length},
            }
        )
    return pool, chains


def consolidate(pool, chains, scores, threshold):
    """Only join accepted fragments. Never discard an accepted singleton."""
    result = np.full(len(pool), -np.inf)
    result[: len(scores)] = scores
    for j, ids in chains.items():
        if np.all(result[ids] >= threshold):
            result[j] = result[ids].mean()
            result[ids] = -np.inf
    return result


def consensus(candidates, scores):
    """CB-16. Require unique appearance in each contributing window."""
    groups = defaultdict(lambda: defaultdict(list))
    for i, c in enumerate(candidates):
        if appearance(c) is not None:
            groups[c["track_id"], appearance(c)][c["y_start"]].append(i)
    p = np.asarray(scores, float)
    result = p.copy()
    for windows in groups.values():
        if len(windows) < 5:
            continue
        for y, ids in windows.items():
            for i in ids:
                if not 0.1 < p[i] < 0.7:
                    continue
                peers = []
                for other, js in windows.items():
                    matches = [j for j in js if similar(candidates[i], candidates[j])]
                    if other == y and len(matches) != 1:
                        break
                    if other != y and len(matches) == 1:
                        peers.extend(matches)
                else:
                    if len(peers) >= 4:
                        median = np.median(p[peers])
                        if median <= 0.15 or median >= 0.75:
                            result[i] = 0.7 * p[i] + 0.3 * median
    return result
