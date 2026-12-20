"""One fixed comparison on the 30 batch 2 holdout wells."""

import gzip
import json
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from configs import metric

from ..data.reader import rows
from .adaptive import variants
from .dedup import deduplicate
from .experiments import matched_chains, smooth
from .quality import predict_quality
from .training import assemble, probabilities

RUN = "gpu-full-best-b02-v1"
FROZEN = {
    "CB-13": 0.40,
    "CB-19": 0.35,
    "CB-18": 0.35,
    "CB-20B": 0.35,
    "CB-20B/PP-2C": 0.35,
    "CB-20C": 0.40,
    "CB-25+CB-18+smooth": 0.35,
}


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
    files = [
        outputs / "classifier" / name / "model.cbm"
        for name in ("CB-1", "CB-2", "CB-18", "CB-25")
    ]
    missing = [
        p
        for p in [
            data / "train_curves.csv",
            *files,
            *(folder / f"{i}.json.gz" for i in ids),
        ]
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing files including {missing[:5]}")
    models = []
    for j, path in enumerate(files):
        cls, loss = (
            (CatBoostClassifier, "Logloss") if j < 2 else (CatBoostRegressor, "RMSE")
        )
        model = cls().load_model(str(path))
        if model.get_all_params()["loss_function"] != loss:
            raise ValueError(f"Wrong objective in {path}")
        models.append(model)
    full = models[0].feature_names_
    hand = [k for k in full if not k.startswith(("query_", "pooled_"))]
    if (
        len(full) != 227
        or len(hand) != 67
        or "branch" not in hand
        or [m.feature_names_ for m in models] != [full, hand, full, hand]
    ):
        raise ValueError("Check CB-1, CB-2, CB-18 and CB-25 feature schemas")
    return ids, folder, models


def predict(c, models):
    a, b = probabilities(models[0], c), probabilities(models[1], c)
    q, h = predict_quality(models[2], c), predict_quality(models[3], c)
    pair = (b + q) / 2
    adjusted = variants(c, pair, list(matched_chains(c)))
    return {
        "CB-13": smooth(c, a),
        "CB-19": smooth(c, b),
        "CB-18": q,
        "CB-20B": adjusted["standard"],
        "CB-20B/PP-2C": adjusted["PP-2C"],
        "CB-20C": smooth(c, (a + b + q) / 3),
        "CB-25+CB-18+smooth": smooth(c, (h + q) / 2),
    }


def run(data, outputs, prepared):
    ids, folder, models = prepared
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
        scores = predict(c, models)
        truth = pd.DataFrame([{"id": i, "zone": row["zone"], "curves": row["curves"]}])
        for name, t in FROZEN.items():
            s = scores[name]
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
    paired = detail.pivot(index="image_id", columns="model", values="curve_pq")
    if pending or paired.shape != (30, 7) or not np.isfinite(paired.values).all():
        raise ValueError(f"Incomplete holdout scores, missing wells {pending}")
    summary = pd.DataFrame(
        {
            "threshold": pd.Series(FROZEN),
            "curve_pq": paired.mean(),
            "scored_wells": paired.count(),
        }
    )
    for ref in ("CB-13", "CB-19", "CB-20B"):
        d = paired.sub(paired[ref], axis=0)
        summary[f"delta_vs_{ref}"] = d.mean()
        summary[f"wins_vs_{ref}"] = (d > 1e-9).sum()
        summary[f"losses_vs_{ref}"] = (d < -1e-9).sum()
    summary = (
        summary.rename_axis("model")
        .reset_index()
        .sort_values("curve_pq", ascending=False)
    )
    dest = outputs / "classifier" / "holdout_26"
    dest.mkdir(parents=True, exist_ok=True)
    summary.to_csv(dest / "models.csv", index=False)
    detail.to_csv(dest / "holdout_by_well.csv", index=False)
    paired.to_csv(dest / "paired.csv")
    return summary, paired
