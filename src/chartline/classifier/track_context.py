"""CB-17. Compute context from one well after standard deduplication."""

import gzip
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from .training import KEYS, split_data

EXTRA = [
    "ctx_" + x
    for x in (
        "other_windows",
        "median_count",
        "count_sd",
        "style_fraction",
        "color_fraction",
        "recurrence",
        "competition",
        "unique_fraction",
        "rank_sd",
        "rank_deviation",
        "color_sd",
        "thickness_sd",
        "coverage_sd",
        "confidence_sd",
        "median_confidence",
        "median_continuity",
        "median_existence",
    )
]


def context(candidates):
    """Use only other candidate-bearing windows within the same detected track."""
    groups = defaultdict(list)
    for i, c in enumerate(candidates):
        groups[c["track_id"]].append(i)
    result = np.zeros((len(candidates), len(EXTRA)))
    for ids in groups.values():
        windows, win, counts = np.unique(
            [candidates[i]["y_start"] for i in ids],
            return_inverse=True,
            return_counts=True,
        )
        n = len(windows) - 1
        if not n:
            continue
        f = pd.DataFrame([candidates[i]["features"] for i in ids])
        rgb = f[["red", "green", "blue"]].to_numpy(float)
        width = f.thickness_px.to_numpy(float)
        style = f[["is_solid", "is_dashed", "is_dotted", "is_unknown"]].to_numpy()
        rank = f.median_x_rank.to_numpy(float)
        quality = f[
            ["row_coverage", "mask_confidence", "continuity", "existence"]
        ].to_numpy(float)
        for k, i in enumerate(ids):
            other = win != win[k]
            sizes = np.delete(counts, win[k])
            same = (style == style[k]).all(axis=1) & other
            color = (np.abs(rgb - rgb[k]).max(axis=1) <= 32) & other
            result[i, :5] = [
                n,
                np.median(sizes),
                sizes.std(),
                np.unique(win[same]).size / n,
                np.unique(win[color]).size / n,
            ]
            if style[k, -1] or width[k] <= 0:
                continue
            hits = np.flatnonzero(
                same & color & (width > 0) & (np.abs(width - width[k]) <= 1)
            )
            freq = np.bincount(win[hits], minlength=n + 1)
            peers = hits[freq[win[hits]] == 1]
            result[i, 5:8] = [
                np.count_nonzero(freq) / n,
                (freq > 1).sum() / n,
                len(peers) / n,
            ]
            if len(peers):
                q = quality[peers]
                result[i, 8:] = [
                    rank[peers].std(),
                    abs(rank[k] - np.median(rank[peers])),
                    rgb[peers].std(axis=0).mean(),
                    width[peers].std(),
                    q[:, 0].std(),
                    q[:, 1].std(),
                    *np.median(q[:, 1:], axis=0),
                ]
    return pd.DataFrame(result, columns=EXTRA)


def predict(model, candidates):
    if not candidates:
        return np.empty(0)
    base = pd.DataFrame([c["features"] | {"branch": c["branch"]} for c in candidates])
    frame = pd.concat([base, context(candidates)], axis=1)
    return model.predict_proba(frame[model.feature_names_])[:, 1]


def prepare(outputs, run, part, ids):
    """Match notebook 15 rows by original index, including unlabeled peers as context."""
    if part not in ("train", "val"):
        raise ValueError(part)
    labels = outputs / "classifier_labels" / run / part
    data, fields = split_data(labels, ids)
    audit = pd.read_csv(labels / "audit.csv.gz", dtype={"image_id": str})
    blocks = []
    for i in ids:
        path = outputs / "train_candidates" / run / part / f"{i}.json.gz"
        with gzip.open(path, "rt") as file:
            well = json.load(file)
        raw = well["candidates"]
        log = audit[audit.image_id == i].sort_values("candidate_index")
        if (
            well["image_id"] != i
            or well["spec"]["sample"] != (part == "train")
            or well["spec"]["run"] != run
            or log.candidate_index.tolist() != list(range(len(raw)))
            or any(
                c[key] != getattr(r, key)
                for c, r in zip(raw, log.itertuples())
                for key in ("track_id", "query_id", "branch", "y_start")
            )
        ):
            raise ValueError(f"Candidate mismatch for {i}")
        keep = log.loc[log.status != "duplicate", "candidate_index"].tolist()
        if keep:
            block = context([raw[j] for j in keep])
            block["image_id"] = i
            block["candidate_index"] = keep
            blocks.append(block)
    merged = data.merge(
        pd.concat(blocks, ignore_index=True), on=KEYS, how="left", validate="one_to_one"
    )
    if not np.isfinite(merged[EXTRA].values).all():
        raise ValueError("Missing candidate context")
    return merged, fields + EXTRA
