"""Label notebook 14 candidates using the competition's Python geometry."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from configs import metric

from ..data.reader import rows
from .dedup import deduplicate


def match_window(candidates, indices, truth, zone):
    """Return original candidate index -> (label, assigned F, original curve index)."""
    gt = {}
    for j in np.flatnonzero(
        (truth.ymax >= zone[:, 1].min()) & (truth.ymin <= zone[:, 3].max())
    ):
        g = metric._prepare_sampled([truth.curves[j]], zone)
        if g is not None:
            gt[int(j)] = g
    if not gt:
        return {}, "unscored"
    pred = {}
    for i in indices:
        # Parse separately: intermediate proposal counts can exceed submission limits.
        arrays = metric._parse_curves(
            [candidates[i]["points"]], ValueError, "candidate"
        )
        clipped = metric._Parts(arrays).window(zone)
        if clipped:
            pred[i] = clipped[0]
    matches = {i: (0, 0.0, -1) for i in pred}
    if pred:
        scores = np.zeros((len(pred), len(gt)))
        bounds = np.array([g.bbox for g in gt.values()])
        targets = list(gt.values())
        for a, p in enumerate(pred.values()):
            x, y, r, b = p.bbox
            near = (
                (bounds[:, 0] <= r + 4)
                & (bounds[:, 2] >= x - 4)
                & (bounds[:, 1] <= b + 4)
                & (bounds[:, 3] >= y - 4)
            )
            for k in np.flatnonzero(near):
                f = metric._pair_f(p, targets[k])
                if f >= metric.PAIR_F_MIN:
                    scores[a, k] = f
        pi, gi = list(pred), list(gt)
        for a, k in zip(*linear_sum_assignment(-scores), strict=True):
            if scores[a, k] > 0:
                matches[pi[a]] = (1, float(scores[a, k]), gi[k])
    return matches, "eligible"


def label_well(candidates, row):
    kept, dropped = deduplicate(candidates)
    truth = metric._Parts(metric._parse_curves(row["curves"], ValueError, "truth"))
    zones = metric._parse_zone(row["zone"])
    windows = defaultdict(list)
    for i in kept:
        windows[candidates[i]["y_start"]].append(i)
    audit = {
        i: ("duplicate", None, None, None, winner) for i, winner in dropped.items()
    }
    for y, indices in windows.items():
        z = zones.copy()
        z[:, 1] = np.maximum(z[:, 1], y)
        z[:, 3] = np.minimum(z[:, 3], y + metric.WINDOW)
        z = z[z[:, 3] > z[:, 1]]
        matches, status = (
            match_window(candidates, indices, truth, z) if len(z) else ({}, "unscored")
        )
        for i in indices:
            if i in matches:
                audit[i] = ("eligible", *matches[i], None)
            else:
                audit[i] = (
                    "clipped" if status == "eligible" else status,
                    None,
                    None,
                    None,
                    None,
                )
    return audit


def build_split(base, run, part, ids, *, resume=True):
    """Cache per-well assignments then stream split CSVs with bounded memory."""
    folder = Path(base) / "train_candidates" / run / part
    out = Path(base) / "classifier_labels" / run / part
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    wanted = set(ids)
    if len(wanted) != len(ids):
        raise ValueError("Duplicate split IDs")
    missing = [i for i in ids if not (folder / f"{i}.json.gz").exists()]
    if missing:
        raise FileNotFoundError(
            f"{part}: waiting for {len(missing)} notebook 14 outputs including {missing[:3]}"
        )
    summary = []
    fields = None
    with (
        gzip.open(out / "rows.tmp", "wt", newline="", compresslevel=1) as data,
        gzip.open(out / "audit.tmp", "wt", newline="", compresslevel=1) as log,
    ):
        writer = csv.writer(data)
        audit_writer = csv.writer(log)
        audit_writer.writerow(
            [
                "image_id",
                "candidate_index",
                "y_start",
                "track_id",
                "query_id",
                "branch",
                "status",
                "label",
                "assigned_f",
                "curve_index",
                "duplicate_of",
            ]
        )
        for row in rows(Path(base) / "train_curves.csv"):
            i = row["id"].strip()
            if i not in wanted:
                continue
            wanted.remove(i)
            src = folder / f"{i}.json.gz"
            with gzip.open(src, "rt") as f:
                well = json.load(f)
            if (
                well["image_id"] != i
                or well["spec"]["sample"] != (part == "train")
                or well["spec"]["run"] != run
            ):
                raise ValueError(f"Unexpected candidate metadata for {src}")
            candidates = well["candidates"]
            dest = cache / f"{i}.json"
            stamp = [
                src.stat().st_size,
                src.stat().st_mtime_ns,
                (Path(base) / "train_curves.csv").stat().st_mtime_ns,
            ]
            cached = json.loads(dest.read_text()) if resume and dest.exists() else {}
            if cached.get("stamp") == stamp:
                labels = cached["labels"]
            else:
                result = label_well(candidates, row)
                labels = [result[j] for j in range(len(candidates))]
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps({"stamp": stamp, "labels": labels}))
                tmp.replace(dest)
            stats = {
                "image_id": i,
                "raw": len(candidates),
                "duplicate": 0,
                "unscored": 0,
                "clipped": 0,
                "eligible": 0,
                "positive": 0,
            }
            for j, (c, record) in enumerate(zip(candidates, labels, strict=True)):
                status, label, *_ = record
                stats[status] += 1
                audit_writer.writerow(
                    [
                        i,
                        j,
                        c["y_start"],
                        c["track_id"],
                        c["query_id"],
                        c["branch"],
                        *record,
                    ]
                )
                if label is None:
                    continue
                stats["positive"] += label
                features = c["features"]
                if fields is None:
                    fields = sorted(features)
                    writer.writerow(["image_id", "candidate_index", "label", *fields])
                if sorted(features) != fields or len(fields) != 226:
                    raise ValueError(f"Feature schema mismatch in {src}")
                writer.writerow([i, j, label, *(features[k] for k in fields)])
            summary.append(stats)
            if len(summary) % 10 == 0 or not wanted:
                print(part, len(summary), "/", len(ids), flush=True)
    if wanted or not fields:
        raise ValueError(
            f"Missing annotations {sorted(wanted)[:5]} or no eligible candidates"
        )
    for name in ("rows", "audit"):
        (out / f"{name}.tmp").replace(out / f"{name}.csv.gz")
    (out / "features.json").write_text(json.dumps(fields))
    df = pd.DataFrame(summary)
    df["negative"] = df.eligible - df.positive
    df.to_csv(out / "summary.csv", index=False)
    return df
