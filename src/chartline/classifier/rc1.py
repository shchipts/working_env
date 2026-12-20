"""Paired RC-1 validation against unchanged trajectories."""

import gzip
import json
from time import perf_counter

import numpy as np
import pandas as pd

from configs import metric

from ..data.reader import rows
from .dedup import deduplicate
from .experiments import smooth
from .gaps import repair
from .oracle import select
from .quality import predict_quality
from .training import assemble, probabilities


def evaluate_well(row, raw, cb2, cb18):
    i = row["id"].strip()
    original = [raw[j] for j in deduplicate(raw)[0]]
    scores = smooth(
        original, (probabilities(cb2, original) + predict_quality(cb18, original)) / 2
    )
    if not np.isfinite(scores).all():
        raise ValueError(i)
    truth = pd.DataFrame([{"id": i, "curves": row["curves"], "zone": row["zone"]}])

    def score(pool, values, t):
        curves = assemble(pool, values, t)
        pred = pd.DataFrame(
            [{"id": i, "curves": json.dumps(curves, separators=(",", ":"))}]
        )
        return metric.score_per_well(
            truth, pred, "id", n_jobs=1, chunk=1600, weighted=False
        )[i]

    fixed = []
    audit = []
    for j, c in enumerate(original):
        new, n, length = repair(c)
        fixed.append(new)
        audit.append((c["points"].count(None), n, length, int(scores[j] >= 0.35)))
    counts = np.asarray(audit).reshape(-1, 4)
    changed = counts[:, 1] > 0
    accepted = counts[:, 3] > 0
    stats = {
        "image_id": i,
        "candidates": len(original),
        "gaps": int(counts[:, 0].sum()),
        "bridged": int(counts[:, 1].sum()),
        "added_px": counts[:, 2].sum(),
        "changed_curves": int(changed.sum()),
        "selected_changed": int((accepted & changed).sum()),
        "selected_bridges": int(counts[accepted, 1].sum()),
    }

    def oracle(pool):
        flags, _ = select(row, pool, already_deduplicated=True)
        return score(pool, flags, 0.5)

    result = []
    for name, scorer, affected in [
        ("Oracle", oracle, changed.any()),
        ("CB-20B", lambda pool: score(pool, scores, 0.35), stats["selected_changed"]),
    ]:
        before = scorer(original)
        value = scorer(fixed) if affected else before
        result.append(
            {
                "image_id": i,
                "model": name,
                "original": before,
                "rc1": value,
                "delta": value - before,
            }
        )
    return result, stats


def run(data, outputs, cb2, cb18, run_id="gpu-full-best-b02-v1"):
    split = pd.read_csv(
        data / "b02_classifier_split.csv", dtype=str, keep_default_na=False
    )
    pending = set(split.loc[split.split == "val", "image_id"])
    if len(pending) != 32 or not split.image_id.is_unique:
        raise ValueError("Check batch 2 validation split")
    folder = outputs / "train_candidates" / run_id / "val"
    dest = outputs / "classifier" / "RC-1"
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    audits = []
    start = perf_counter()
    for row in rows(data / "train_curves.csv"):
        i = row["id"].strip()
        if i not in pending:
            continue
        with gzip.open(folder / f"{i}.json.gz", "rt") as f:
            w = json.load(f)
        if (
            w["image_id"] != i
            or w["spec"]["sample"]
            or w["spec"]["run"] != run_id
            or any(c["image_id"] != i for c in w["candidates"])
        ):
            raise ValueError(f"Check validation candidates for {i}")
        result, stats = evaluate_well(row, w["candidates"], cb2, cb18)
        records.extend(result)
        audits.append(stats)
        pending.remove(i)
        print(
            len(audits),
            "/ 32",
            i,
            stats["bridged"],
            "bridges",
            round(perf_counter() - start, 1),
            "s",
            flush=True,
        )
        if not pending:
            break
    wells = pd.DataFrame(records)
    if pending or not np.isfinite(wells[["original", "rc1"]]).all().all():
        raise ValueError(f"Incomplete scores or missing wells {pending}")
    audit = pd.DataFrame(audits)
    summary = (
        wells.groupby("model")
        .agg(
            original=("original", "mean"),
            rc1=("rc1", "mean"),
            delta=("delta", "mean"),
            wins=("delta", lambda x: (x > 1e-9).sum()),
            losses=("delta", lambda x: (x < -1e-9).sum()),
        )
        .reset_index()
    )
    summary["ties"] = 32 - summary.wins - summary.losses
    for name, table in [("by_well", wells), ("audit", audit), ("summary", summary)]:
        table.to_csv(dest / f"{name}.csv", index=False)
    return summary, wells, audit
