"""Validation only. Oracle selections never enter classifier decisions."""

import gzip
import json
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from configs import metric

from ..data.reader import rows
from .dedup import deduplicate
from .experiments import GRID, smooth
from .oracle import select
from .postprocessing import consensus, consolidate, fragments
from .training import assemble, probabilities


def variants(c, p, q, grid=GRID):
    pool, chains = fragments(c)
    blend = (p + q) / 2
    adjusted = smooth(c, blend)
    for name, s in [
        ("CB-7", blend),
        ("CB-13", smooth(c, p)),
        ("CB-14", adjusted),
        ("CB-16", consensus(c, blend)),
    ]:
        for t in grid:
            yield name, t, c, s
    for t in grid:
        yield "CB-14+FC-1", t, pool, consolidate(pool, chains, adjusted, t)


def evaluate_well(row, c, p, q, grid=GRID, oracle=True):
    i = row["id"].strip()
    truth = pd.DataFrame([{"id": i, "zone": row["zone"], "curves": row["curves"]}])
    cache = {}

    def score(pool, s, t):
        key = tuple(np.flatnonzero(s >= t))
        if key not in cache:
            pred = pd.DataFrame([{"id": i, "curves": json.dumps(assemble(pool, s, t))}])
            cache[key] = metric.score_per_well(
                truth, pred, "id", n_jobs=1, chunk=1600, weighted=False
            )[i]
        return cache[key]

    results = []
    changes = 0
    for name, t, pool, s in variants(c, p, q, grid):
        if name == "CB-16":
            changes = int(np.count_nonzero(s != (p + q) / 2))
        results.append(
            {
                "image_id": i,
                "model": name,
                "threshold": t,
                "curve_pq": score(pool, s, t),
                "selected": int((s >= t).sum()),
                "joined": int((s[len(c) :] >= t).sum()),
            }
        )
    audit = {
        "image_id": i,
        "candidates": len(c),
        "chains": len(pool) - len(c),
        "consensus_changes": changes,
    }
    if oracle:
        for name, items in [("original", c), ("expanded", pool)]:
            if name == "expanded" and len(c) == len(pool):
                audit[name] = audit["original"]
                continue
            flags, _ = select(row, items, already_deduplicated=True)
            audit[name] = score(items, flags, 0.5)
        audit["gain"] = audit["expanded"] - audit["original"]
    return results, audit


def run(
    data,
    outputs,
    run_id="gpu-full-best-b02-v1",
    grid=GRID,
    oracle=True,
    tag="baseline",
    models=("CB-1", "CB-2"),
):
    start = perf_counter()
    split = pd.read_csv(
        data / "b02_classifier_split.csv", dtype=str, keep_default_na=False
    )
    pending = set(split.loc[split.split == "val", "image_id"])
    if len(pending) != 32 or not split.image_id.is_unique or not len(grid):
        raise ValueError(
            "Expected 32 validation wells, unique IDs and a nonempty threshold grid"
        )
    base = outputs / "classifier"
    dest = base / "experiments_21" / run_id / tag
    dest.mkdir(parents=True, exist_ok=True)
    a, b = [
        CatBoostClassifier().load_model(str(base / m / "model.cbm")) for m in models
    ]
    records = []
    audits = []
    for row in rows(data / "train_curves.csv"):
        i = row["id"].strip()
        if i not in pending:
            continue
        with gzip.open(
            outputs / "train_candidates" / run_id / "val" / f"{i}.json.gz", "rt"
        ) as f:
            w = json.load(f)
        if w["image_id"] != i or w["spec"]["sample"] or w["spec"]["run"] != run_id:
            raise ValueError(i)
        raw = w["candidates"]
        c = [raw[j] for j in deduplicate(raw)[0]]
        result, audit = evaluate_well(
            row, c, probabilities(a, c), probabilities(b, c), grid, oracle
        )
        records.extend(result)
        audits.append(audit)
        pending.remove(i)
        print(
            len(audits),
            "/ 32",
            i,
            audit["chains"],
            "chains",
            round(perf_counter() - start, 1),
            "s",
            flush=True,
        )
        if not pending:
            break
    if pending:
        raise ValueError(pending)
    wells = pd.DataFrame(records)
    audit = pd.DataFrame(audits)
    table = wells.groupby(["model", "threshold"], as_index=False).agg(
        curve_pq=("curve_pq", "mean"),
        joined=("joined", "sum"),
        selected=("selected", "sum"),
    )
    best = (
        table.loc[table.groupby("model").curve_pq.idxmax()]
        .sort_values("curve_pq", ascending=False)
        .copy()
    )
    paired = wells.merge(best[["model", "threshold"]]).pivot(
        index="image_id", columns="model", values="curve_pq"
    )
    delta = paired.sub(paired["CB-13"], axis=0)
    for col, values in [
        ("delta_vs_CB13", delta.mean()),
        ("wins", (delta > 1e-9).sum()),
        ("losses", (delta < -1e-9).sum()),
    ]:
        best[col] = best.model.map(values)
    for name, df in [
        ("models", best),
        ("thresholds", table),
        ("by_well", wells),
        ("audit", audit),
    ]:
        df.to_csv(dest / f"{name}.csv", index=False)
    print(dest)
    return best, table, wells, audit
