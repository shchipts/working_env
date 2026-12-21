"""Evaluate smoothed CB-2 on the 30 batch 2 holdout wells."""

import gzip
import json
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from configs import metric

from ..data.reader import rows
from .dedup import deduplicate
from .smoothing import smooth
from .training import assemble, probabilities

RUN = "gpu-full-best-b02-v1"
THRESHOLD = 0.35


def prepare(data, outputs):
    split = pd.read_csv(
        data / "b02_classifier_split.csv", dtype=str, keep_default_na=False
    )
    if not split.image_id.is_unique or split.split.value_counts().to_dict() != {
        "train": 250,
        "val": 32,
        "holdout": 30,
    }:
        raise ValueError("Check batch 2 split")
    ids = split.loc[split.split == "holdout", "image_id"].tolist()
    folder = outputs / "train_candidates" / RUN / "holdout"
    path = outputs / "classifier/CB-2/model.cbm"
    missing = [
        p
        for p in [
            data / "train_curves.csv",
            path,
            *(folder / f"{i}.json.gz" for i in ids),
        ]
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing files including {missing[:5]}")
    model = CatBoostClassifier().load_model(str(path))
    fields = model.feature_names_
    if (
        model.get_all_params()["loss_function"] != "Logloss"
        or len(fields) != 67
        or "branch" not in fields
        or any(k.startswith(("query_", "pooled_")) for k in fields)
    ):
        raise ValueError(f"Expected CB-2 classifier in {path}")
    return ids, folder, model


def run(data, outputs, prepared):
    ids, folder, model = prepared
    pending = set(ids)
    records = []
    start = perf_counter()
    for row in rows(data / "train_curves.csv"):
        i = row["id"].strip()
        if i not in pending:
            continue
        with gzip.open(folder / f"{i}.json.gz", "rt") as file:
            well = json.load(file)
        raw = well["candidates"]
        if (
            well["image_id"] != i
            or well["spec"]["sample"]
            or well["spec"]["run"] != RUN
            or any(x.get("image_id", i) != i for x in raw)
        ):
            raise ValueError(f"Wrong candidate metadata for {i}")
        for candidate in raw:
            candidate.setdefault("image_id", i)
        c = [raw[j] for j in deduplicate(raw)[0]]
        s = smooth(c, probabilities(model, c))
        truth = pd.DataFrame([{"id": i, "zone": row["zone"], "curves": row["curves"]}])
        name, t = "CB-19", THRESHOLD
        if s.shape != (len(c),) or not np.isfinite(s).all():
            raise ValueError(f"Invalid scores for {i} {name}")
        curves = assemble(c, s, t)
        pred = pd.DataFrame(
            [{"id": i, "curves": json.dumps(curves, separators=(",", ":"))}]
        )
        value = metric.score_per_well(
            truth, pred, "id", n_jobs=1, chunk=1600, weighted=False
        )[i]
        records.append((i, name, t, value, len(c), int((s >= t).sum())))
        pending.remove(i)
        print(
            30 - len(pending),
            "/ 30",
            i,
            round(perf_counter() - start, 1),
            "s",
            flush=True,
        )
        if not pending:
            break
    detail = pd.DataFrame(
        records,
        columns=[
            "image_id",
            "model",
            "threshold",
            "curve_pq",
            "candidates",
            "accepted",
        ],
    )
    if pending or len(detail) != 30 or not np.isfinite(detail.curve_pq).all():
        raise ValueError(f"Incomplete holdout scores, missing wells {pending}")
    summary = detail.groupby(["model", "threshold"], as_index=False).agg(
        curve_pq=("curve_pq", "mean"), scored_wells=("image_id", "size")
    )
    dest = outputs / "classifier/holdout_cb19"
    dest.mkdir(parents=True, exist_ok=True)
    summary.to_csv(dest / "models.csv", index=False)
    detail.to_csv(dest / "holdout_by_well.csv", index=False)
    return summary, detail
