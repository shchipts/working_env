"""CB-1 / CB-2 fitting and CB-6 evaluation on complete wells."""

import gzip
import json
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from configs import metric

from ..data.reader import rows

KEYS = ["image_id", "candidate_index"]
GRID = np.arange(10, 91, 5) / 100


def split_data(folder, ids):
    fields = json.loads((folder / "features.json").read_text())
    data = pd.read_csv(folder / "rows.csv.gz", dtype={"image_id": str})
    audit = pd.read_csv(folder / "audit.csv.gz", dtype={"image_id": str})
    eligible = audit[audit.status == "eligible"]
    joined = data.merge(
        eligible[KEYS + ["label", "branch"]], on=KEYS + ["label"], validate="one_to_one"
    )
    if (
        len(joined) != len(data)
        or len(eligible) != len(data)
        or data.duplicated(KEYS).any()
    ):
        raise ValueError(f"Audit mismatch in {folder}")
    summary = pd.read_csv(folder / "summary.csv", dtype={"image_id": str}).set_index(
        "image_id", verify_integrity=True
    )
    counts = joined.groupby("image_id").size()
    if (
        set(summary.index) != set(ids)
        or set(audit.image_id) - set(ids)
        or not counts.reindex(summary.index, fill_value=0).eq(summary.eligible).all()
    ):
        raise ValueError(f"Split or count mismatch in {folder}")
    if len(set(fields)) != 226 or set(fields) != set(data) - set(KEYS + ["label"]):
        raise ValueError("Unexpected feature schema")
    fields = fields + ["branch"]
    if not np.isfinite(joined[fields].values).all() or set(joined.label) != {0, 1}:
        raise ValueError("Check finite inputs and both classes")
    return joined, fields


def weights(frame):
    w = frame.groupby("image_id").label.transform("size") ** (-0.5)
    return w / w.mean()


def fit(train, val, fields, name, out, iterations=None):
    start = perf_counter()
    sizes = {"CB-1": 227, "CB-2": 67, "CB-8": 227, "CB-18": 227, "CB-25": 67}
    if name == "CB-17":
        from .track_context import EXTRA

        if fields[227:] != EXTRA:
            raise ValueError("Unexpected track context")
        sizes[name] = 227 + len(EXTRA)
    if name not in sizes:
        raise ValueError(name)
    fields = [
        f
        for f in fields
        if name not in ("CB-2", "CB-25") or not f.startswith(("query_", "pooled_"))
    ]
    if len(fields) != sizes[name] or "branch" not in fields:
        raise ValueError("Feature mismatch")
    folder = out / name
    folder.mkdir(exist_ok=True, parents=True)
    regression = name in ("CB-18", "CB-25")
    loss = "RMSE" if regression else "Logloss"
    target = "assigned_f" if regression else "label"
    if target in fields:
        raise ValueError("Target leakage")
    estimator = CatBoostRegressor if regression else CatBoostClassifier
    model = estimator(
        iterations=iterations
        if iterations is not None
        else (250 if name == "CB-8" else 500),
        depth=4 if name == "CB-8" else 6,
        learning_rate=0.05,
        loss_function=loss,
        random_seed=42,
        task_type="CPU",
        allow_writing_files=False,
        verbose=50,
    )

    def pool(df):
        return Pool(df[fields], label=df[target], weight=weights(df))

    model.fit(
        pool(train), eval_set=pool(val), early_stopping_rounds=50, use_best_model=True
    )
    seconds = perf_counter() - start
    model.save_model(str(folder / "model.cbm"))
    (folder / "features.json").write_text(json.dumps(fields))
    hist = pd.DataFrame({k: v[loss] for k, v in model.get_evals_result().items()})
    hist.index += 1
    hist.to_csv(folder / "history.csv", index_label="iteration")
    importance = pd.Series(model.feature_importances_, index=fields).sort_values(
        ascending=False
    )
    importance.to_csv(
        folder / "importance.csv", index_label="feature", header=["importance"]
    )
    (folder / "fit.json").write_text(
        json.dumps(
            {"trees": model.tree_count_, "fit_s": seconds, "features": len(fields)}
        )
    )
    return model


def probabilities(model, candidates):
    if not candidates:
        return np.empty(0)
    frame = pd.DataFrame([c["features"] | {"branch": c["branch"]} for c in candidates])
    return model.predict_proba(frame[model.feature_names_])[:, 1]


def assemble(candidates, scores, threshold):
    """Reuse slots only across different windows. Nulls prevent artificial segments."""
    slots = []
    used = set()
    sizes = []
    total = 0
    last = None
    for j in sorted(
        np.flatnonzero(scores >= threshold),
        key=lambda j: (candidates[j]["y_start"], -scores[j]),
    ):
        item = candidates[j]
        y = item["y_start"]
        if last != y:
            used.clear()
            last = y
        points = item["points"]
        length = item["features"]["length_px"]
        if total + len(points) > metric.MAX_POINTS or length > metric.MAX_CURVE_LENGTH:
            raise ValueError("Point or curve length limit exceeded")
        slot = next(
            (
                k
                for k, s in enumerate(sizes)
                if k not in used and s + length <= metric.MAX_CURVE_LENGTH
            ),
            len(slots),
        )
        if slot == len(slots):
            if slot >= metric.MAX_CURVES:
                raise ValueError("Too many simultaneous predictions")
            slots.append([])
            sizes.append(0.0)
        else:
            slots[slot].append(None)
        slots[slot].extend(points)
        sizes[slot] += length
        total += len(points)
        used.add(slot)
    return slots


def evaluate(
    base, run, part, ids, models, out, thresholds=None, *, validation_suite=None
):
    """Run the published scorer for each threshold. Never freeze label assignments."""
    start = perf_counter()
    outputs = (
        base if (base / "b02_classifier_split.csv").is_file() else base / "outputs"
    )
    data = base if outputs == base else base / "data"
    folder = outputs / "train_candidates" / run / part
    audit = pd.read_csv(
        outputs / "classifier_labels" / run / part / "audit.csv.gz",
        dtype={"image_id": str},
    )
    grids = {name: GRID for name in [*models, "existence"]} | {"all": [0.0]}
    if thresholds is not None:
        grids = {name: [value] for name, value in thresholds.items()}
    if part == "holdout" and (thresholds is None or len(grids) != 1):
        raise ValueError("Use one frozen model and threshold for holdout")
    if validation_suite is not None:
        if part != "val" or thresholds is not None:
            raise ValueError("Experiment sweep requires validation only")
        grids, predict_suite = validation_suite
    results = []
    pending = set(ids)
    for row in rows(data / "train_curves.csv"):
        i = row["id"].strip()
        if i not in pending:
            continue
        pending.remove(i)
        with gzip.open(folder / f"{i}.json.gz", "rt") as f:
            well = json.load(f)
        raw = well["candidates"]
        log = audit[audit.image_id == i].sort_values("candidate_index")
        if (
            well["image_id"] != i
            or well["spec"]["sample"]
            or well["spec"]["run"] != run
            or log.candidate_index.tolist() != list(range(len(raw)))
        ):
            raise ValueError(f"Check full-window candidates for {i}")
        candidates = []
        for c, r in zip(raw, log.itertuples(), strict=True):
            if any(
                c[k] != getattr(r, k)
                for k in ("track_id", "query_id", "branch", "y_start")
            ):
                raise ValueError(f"Candidate order mismatch for {i}")
            if r.status != "duplicate":
                candidates.append(c)
        truth = pd.DataFrame([{"id": i, "zone": row["zone"], "curves": row["curves"]}])
        cache = {}
        predictions = (
            predict_suite(i, candidates) if validation_suite is not None else {}
        )
        for name, grid in grids.items():
            scores = (
                predictions[name]
                if validation_suite is not None
                else probabilities(models[name], candidates)
                if name in models
                else np.array([c["existence"] for c in candidates])
            )
            if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid probabilities for {name} on {i}")
            for t in grid:
                # The same selected set can be reused within one model.
                key = (name, (scores >= t).tobytes())
                if key not in cache:
                    curves = assemble(candidates, scores, t)
                    pred = pd.DataFrame(
                        [{"id": i, "curves": json.dumps(curves, separators=(",", ":"))}]
                    )
                    cache[key] = metric.score_per_well(
                        truth, pred, "id", n_jobs=1, chunk=1600, weighted=False
                    )[i]
                results.append((i, name, t, cache[key]))
        print(
            part,
            len(ids) - len(pending),
            "/",
            len(ids),
            i,
            round(perf_counter() - start, 1),
            "s",
            flush=True,
        )
    if pending:
        raise ValueError(f"Missing truth {sorted(pending)}")
    detail = pd.DataFrame(
        results, columns=["image_id", "model", "threshold", "curve_pq"]
    )
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / f"{part}_by_well.csv", index=False)
    table = detail.groupby(["model", "threshold"], as_index=False).agg(
        curve_pq=("curve_pq", "mean"), scored_wells=("curve_pq", "count")
    )
    if (table.scored_wells == 0).any():
        raise ValueError("No scored wells")
    (out / f"{part}_runtime.json").write_text(
        json.dumps({"evaluation_s": perf_counter() - start})
    )
    return table


def compare(models, val, table, out):
    summary = []
    for name, model in models.items():
        p = model.predict_proba(val[model.feature_names_])[:, 1]
        scores = table[table.model == name]
        best = scores.loc[scores.curve_pq.idxmax()]
        folder = out / name
        config = json.loads((folder / "fit.json").read_text()) | {
            "model": name,
            "threshold": float(best.threshold),
            "curve_pq": float(best.curve_pq),
        }
        (folder / "selection.json").write_text(json.dumps(config, indent=2))
        summary.append(config)
        for k, r in scores.iterrows():
            precision, recall, f1, _ = precision_recall_fscore_support(
                val.label, p >= r.threshold, average="binary", zero_division=0
            )
            table.loc[k, ["precision", "recall", "f1", "roc_auc"]] = [
                precision,
                recall,
                f1,
                roc_auc_score(val.label, p),
            ]
    table.to_csv(out / "comparison/thresholds.csv", index=False)
    ranked = pd.DataFrame(summary).sort_values("curve_pq", ascending=False)
    ranked.to_csv(out / "comparison/models.csv", index=False)
    return ranked
