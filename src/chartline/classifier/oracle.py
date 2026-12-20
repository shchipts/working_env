"""Validation only. Select fixed, deduplicated trajectories using ground truth."""

import gzip
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from configs import metric

from ..data.reader import rows
from .dedup import deduplicate
from .training import assemble


def optimal(scores):
    """Maximize 2 sum(F)/(n_truth + matches) via fractional assignment.

    At ratio q each positive edge earns 2F-q. Zero edges are fillers.
    Removing unmatched predictions never hurts. Reassigning the selected
    rows by official maximum sum F can only improve their score.
    """
    s = np.where(scores >= metric.PAIR_F_MIN, scores, 0.0)
    q = 0.0
    for _ in range(min(s.shape) + 2):
        a, b = linear_sum_assignment(-np.maximum(2 * s - q, 0))
        f = s[a, b]
        keep = f > 0
        value = 2 * f.sum() / (s.shape[1] + keep.sum())
        if value <= q + 1e-12:
            return a[keep], float(value)
        q = value
    raise RuntimeError("Assignment did not converge")


def select(row, candidates, *, already_deduplicated=False):
    truth = metric._Parts(metric._parse_curves(row["curves"], ValueError, "truth"))
    zone = metric._parse_zone(row["zone"])
    groups = defaultdict(list)
    for j in (
        range(len(candidates)) if already_deduplicated else deduplicate(candidates)[0]
    ):
        groups[candidates[j]["y_start"]].append(j)
    chosen = np.zeros(len(candidates))
    windows = []
    step = metric.WINDOW
    for y in range(
        int(zone[:, 1].min() // step) * step, int(np.ceil(zone[:, 3].max())), step
    ):
        z = zone.copy()
        z[:, 1] = np.maximum(z[:, 1], y)
        z[:, 3] = np.minimum(z[:, 3], y + step)
        z = z[z[:, 1] < z[:, 3]]
        if not len(z):
            continue
        targets = truth.window(z)
        if not targets:
            continue
        ids = []
        pred = []
        for j in groups[y]:
            parts = metric._parse_curves(
                [candidates[j]["points"]], ValueError, "candidate"
            )
            clipped = metric._Parts(parts).window(z)
            if clipped:
                ids.append(j)
                pred.append(clipped[0])
        matrix = np.zeros((len(pred), len(targets)))
        bounds = np.array([t.bbox for t in targets])
        for a, p in enumerate(pred):
            l, t, r, b = p.bbox
            near = (
                (bounds[:, 0] <= r + 4)
                & (bounds[:, 2] >= l - 4)
                & (bounds[:, 1] <= b + 4)
                & (bounds[:, 3] >= t - 4)
            )
            for k in np.flatnonzero(near):
                matrix[a, k] = metric._pair_f(p, targets[k])
        selected, pq = optimal(matrix)
        for a in selected:
            chosen[ids[a]] = 1
        windows.append(
            (
                row["id"],
                y,
                len(targets),
                len(ids),
                len(selected),
                len(targets) - len(selected),
                pq,
            )
        )
    return chosen, windows


def run(data, outputs, run_id="gpu-full-best-b02-v1"):
    split = pd.read_csv(
        data / "b02_classifier_split.csv", dtype=str, keep_default_na=False
    )
    pending = set(split.loc[split.split == "val", "image_id"])
    if not split.image_id.is_unique or len(pending) != 32:
        raise ValueError("Expected 32 validation wells and unique IDs")
    folder = outputs / "train_candidates" / run_id / "val"
    dest = outputs / "classifier" / "oracle" / run_id
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    details = []
    for row in rows(data / "train_curves.csv"):
        i = row["id"].strip()
        if i not in pending:
            continue
        pending.remove(i)
        with gzip.open(folder / f"{i}.json.gz", "rt") as f:
            well = json.load(f)
        if (
            well["image_id"] != i
            or well["spec"]["sample"]
            or well["spec"]["run"] != run_id
        ):
            raise ValueError(f"Incorrect validation input for {i}")
        candidates = well["candidates"]
        chosen, windows = select(row, candidates)
        details.extend(windows)
        curves = assemble(candidates, chosen, 0.5)
        truth = pd.DataFrame([{"id": i, "curves": row["curves"], "zone": row["zone"]}])
        pred = pd.DataFrame([{"id": i, "curves": json.dumps(curves)}])
        official = metric.score_per_well(
            truth, pred, "id", n_jobs=1, chunk=1600, weighted=False
        )[i]
        expected = np.mean([w[-1] for w in windows]) if windows else np.nan
        records.append((i, official, expected, len(windows), int(chosen.sum())))
        print(len(records), i, official, flush=True)
        if not pending:
            break
    if pending:
        raise ValueError(f"Missing annotations {pending}")
    detail = pd.DataFrame(
        details,
        columns=[
            "image_id",
            "y_start",
            "truth",
            "eligible",
            "selected",
            "missed",
            "oracle",
        ],
    )
    detail.to_csv(dest / "windows.csv", index=False)
    result = pd.DataFrame(
        records,
        columns=["image_id", "oracle_pq", "window_optimum", "windows", "selected"],
    )
    baseline = outputs / "classifier/comparison/val_by_well.csv"
    if baseline.is_file():
        prior = pd.read_csv(baseline, dtype={"image_id": str})
        ref = prior[(prior.model == "CB-1") & (prior.threshold == 0.4)].set_index(
            "image_id"
        )
        result["cb1"] = result.image_id.map(ref.curve_pq)
        result["headroom"] = result.oracle_pq - result.cb1
    result.to_csv(dest / "by_well.csv", index=False)
    if not np.allclose(result.oracle_pq, result.window_optimum, atol=1e-6, rtol=0):
        print(
            "Check scoring discrepancies before interpreting the official score as a ceiling."
        )
    print(dest)
    return result
