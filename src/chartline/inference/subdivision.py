"""TD-2 validation pilot. Subdivide only planned parent windows."""

import gzip
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import pandas as pd

from configs import metric

from ..classifier.dedup import deduplicate
from ..classifier.smoothing import smooth
from ..classifier.training import assemble, probabilities
from ..tracks.reader import boxes, index, scan
from .generation import _windows, read_well
from .tracks import plan


def subdivide(tracks, jobs, min_width=300):
    """Two 60% crops share 20% of parent width. Keep parent layout features."""
    children = []
    mapping = {}
    next_id = max(int(t["track_id"]) for t in tracks) + 1
    for t in tracks:
        l, r = int(t["left"]), int(t["right"])
        if r - l < min_width:
            continue
        width = round(0.6 * (r - l))
        mapping[t["track_id"]] = []
        for x in (l, r - width):
            child = t | {
                "left": x,
                "right": x + width,
                "track_id": next_id,
                "parent_id": t["track_id"],
            }
            children.append(child)
            mapping[t["track_id"]].append(child)
            next_id += 1
    crops = [
        (y, t["track_id"], (t["left"], a, t["right"], b))
        for y, k, (_, a, _, b) in jobs
        for t in mapping.get(k, [])
    ]
    return children, crops, set(mapping)


def variants(original, extra, parents):
    yield "TD-2A", original
    yield "TD-2B", [c for c in original if c["track_id"] not in parents] + extra
    yield "TD-2C", original + extra


def score(i, row, raw, model):
    kept, dropped = deduplicate(raw)
    candidates = [raw[j] for j in kept]
    p = smooth(candidates, probabilities(model, candidates))
    curves = assemble(candidates, p, 0.35)
    truth = pd.DataFrame([{"id": i, "zone": row["zone"], "curves": row["curves"]}])
    pred = pd.DataFrame(
        [{"id": i, "curves": json.dumps(curves, separators=(",", ":"))}]
    )
    pq = metric.score_per_well(truth, pred, "id", n_jobs=1, chunk=1600, weighted=False)[
        i
    ]
    return {
        "raw": len(raw),
        "duplicates": len(dropped),
        "selected": int((p >= 0.35).sum()),
        "curve_pq": pq,
    }


def pilot(
    model, classifier, scans, original_dir, saved, annotations, out, run, resume=True
):
    out.mkdir(exist_ok=True, parents=True)
    files = index(scans)
    results = []
    layout = []
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
        for i, row in annotations.items():
            start = perf_counter()
            image, tracks = saved[i]
            size = (int(image["image_width"]), int(image["image_height"]))
            zones = [b for _, b in boxes(row, *size)]
            jobs = plan(tracks, zones=zones)
            baseline = read_well(original_dir / f"{i}.json.gz")
            spec = baseline["spec"]
            if (
                baseline["image_id"] != i
                or spec["run"] != run
                or spec["sample"]
                or spec["threshold"] != 0.1
                or spec["secondary"] != "fallback"
                or baseline["windows"] != len(jobs)
            ):
                raise ValueError(
                    f"{i}: check notebook 14 validation files and track tables"
                )
            children, crops, parents = subdivide(tracks, jobs)
            active = {k for _, k, _ in crops}
            layout.extend(
                {
                    "image_id": i,
                    "parent_id": t["parent_id"],
                    "child_id": t["track_id"],
                    "left": t["left"],
                    "right": t["right"],
                    "top": t["top"],
                    "bottom": t["bottom"],
                }
                for t in children
                if t["track_id"] in active
            )
            path = out / f"{i}.json.gz"
            config = {
                "image_id": i,
                "run": run,
                "crops": json.loads(json.dumps(crops)),
                "version": 1,
            }
            print(
                i,
                len(jobs),
                "baseline windows,",
                len(crops),
                "additional crops",
                flush=True,
            )
            if resume and path.exists():
                cache = read_well(path)
                if cache["spec"] != config:
                    raise ValueError(f"Stale {path}. Set resume=False")
                extra = cache["candidates"]
            else:
                with scan({"scans": scans}, files, i) as im:
                    if im.size != size:
                        raise ValueError(f"Wrong scan size for {i}")
                    extra = list(
                        _windows(
                            pool, model, im, i, image, children, crops, 2, 0.1, True
                        )
                    )
                tmp = path.with_suffix(".tmp")
                with gzip.open(tmp, "wt", compresslevel=1) as f:
                    json.dump(
                        {"spec": config, "candidates": extra},
                        f,
                        allow_nan=False,
                        default=lambda v: v.item(),
                    )
                tmp.replace(path)
            for name, raw in variants(baseline["candidates"], extra, parents):
                stats = score(i, row, raw, classifier)
                results.append(dict(image_id=i, variant=name, **stats))
                print(name, stats, flush=True)
            print(i, round(perf_counter() - start, 1), "seconds", flush=True)
            detail = pd.DataFrame(results)
            detail.to_csv(out / "by_well.csv", index=False)
            pd.DataFrame(layout).to_csv(out / "subtracks.csv", index=False)
    return detail
