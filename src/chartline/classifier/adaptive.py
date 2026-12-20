"""PP-2 comparisons on the same adjacent-window matches as CB-13."""

import itertools

import numpy as np

from .experiments import _cost, matched_chains
from .quality import predict_quality
from .training import probabilities

THRESHOLDS = {"CB-13": 0.40, "CB-20B": 0.35}
MODES = ("standard", "PP-2A", "PP-2B", "PP-2C")


def variants(candidates, scores, chains):
    """Independent median blends from the original scores. No geometry changes."""
    raw = np.asarray(scores, dtype=float)
    result = {mode: raw.copy() for mode in MODES}
    for chain in chains:
        p = raw[chain]
        median = np.median(p)
        standard = 0.5 * (p + median)
        result["standard"][chain] = standard
        result["PP-2A"][chain] = np.where((p <= 0.10) | (p >= 0.90), p, standard)
        # Each endpoint has one link. For interior nodes trust the weaker link.
        cost = np.array(
            [_cost(candidates[i], candidates[j]) for i, j in itertools.pairwise(chain)]
        )
        local = np.maximum(np.r_[cost[0], cost], np.r_[cost, cost[-1]])
        weight = 0.75 - local
        result["PP-2B"][chain] = (1 - weight) * p + weight * median
        # Standard deviation ranges from 0 to 0.5 for scores in [0,1].
        weight = 0.75 * np.clip(1 - 2 * p.std(), 0, 1)
        result["PP-2C"][chain] = (1 - weight) * p + weight * median
    return result


def validation_suite(cb1, cb2, cb18, audit):
    grids = {f"{base}/{mode}": [t] for base, t in THRESHOLDS.items() for mode in MODES}

    def predict(image_id, candidates):
        chains = list(matched_chains(candidates))
        raw = {
            "CB-13": probabilities(cb1, candidates),
            "CB-20B": (
                probabilities(cb2, candidates) + predict_quality(cb18, candidates)
            )
            / 2,
        }
        predictions = {}
        for base, scores in raw.items():
            t = THRESHOLDS[base]
            adjusted = variants(candidates, scores, chains)
            reference = adjusted["standard"] >= t
            for mode, values in adjusted.items():
                name = f"{base}/{mode}"
                predictions[name] = values
                selected = values >= t
                audit.append(
                    {
                        "image_id": image_id,
                        "model": name,
                        "chains": len(chains),
                        "candidates": len(values),
                        "accepted": int(selected.sum()),
                        "added": int((selected & ~reference).sum()),
                        "removed": int((~selected & reference).sum()),
                    }
                )
        return predictions

    return grids, predict
