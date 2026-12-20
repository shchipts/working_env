"""Cross-track suppression on raw source coordinates, shared by train and test."""

from collections import defaultdict
from functools import cached_property
from math import dist

import numpy as np
from scipy.spatial import cKDTree


class Proposal:
    def __init__(self, index, candidate):
        self.index = index
        self.candidate = candidate
        f = candidate["features"]
        self.quality = (
            0.4 * f["existence"]
            + 0.3 * f["mask_confidence"]
            + 0.2 * f["semantic_confidence"]
            + 0.1 * f["continuity"]
        )
        self.color = tuple(f[k] for k in ("red", "green", "blue"))
        self.style = next(
            (k for k in ("solid", "dashed", "dotted") if f["is_" + k]), None
        )
        self.vertices = np.asarray(
            [v if v is not None else (np.nan, np.nan) for v in candidate["points"]],
            float,
        )
        self.lo = np.nanmin(self.vertices, axis=0)
        self.hi = np.nanmax(self.vertices, axis=0)

    @cached_property
    def samples(self):
        chunks = []
        for part in np.split(
            self.vertices, np.flatnonzero(np.isnan(self.vertices[:, 0]))
        ):
            part = part[np.isfinite(part[:, 0])]
            if len(part) < 2:
                continue
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(part, axis=0).T))]
            t = np.r_[np.arange(s[-1]), s[-1]]
            chunks.append(np.column_stack([np.interp(t, s, v) for v in part.T]))
        return np.concatenate(chunks)

    @cached_property
    def tree(self):
        return cKDTree(self.samples, balanced_tree=False, compact_nodes=False)

    def duplicate(self, other):
        if self.style and other.style and self.style != other.style:
            return False
        if dist(self.color, other.color) > 45:
            return False
        if np.any(self.lo > other.hi + 2) or np.any(other.lo > self.hi + 2):
            return False
        for a, b in ((self, other), (other, self)):
            inside = ((a.samples >= b.lo - 2) & (a.samples <= b.hi + 2)).all(axis=1)
            if inside.mean() < 0.9:
                return False
            distances = b.tree.query(a.samples, distance_upper_bound=2 + 1e-9)[0]
            if np.isfinite(distances).mean() < 0.9:
                return False
        return True


def deduplicate(candidates):
    """Return original retained indices and a dropped-index to winner-index map."""
    groups = defaultdict(list)
    for i, c in enumerate(candidates):
        groups[c["image_id"], c["y_start"]].append(Proposal(i, c))
    dropped = {}
    for group in groups.values():
        kept = []
        for item in sorted(group, key=lambda p: -p.quality):
            for winner in kept:
                if item.duplicate(winner):
                    dropped[item.index] = winner.index
                    break
            else:
                kept.append(item)
    return [i for i in range(len(candidates)) if i not in dropped], dropped
