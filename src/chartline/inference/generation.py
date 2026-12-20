"""Bounded CPU pipeline around a single GPU model, with atomic per-well output."""

import gzip
import json
import multiprocessing as mp
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from ..tracks.reader import boxes, index, scan
from .features import extract_features
from .reconstruction import reconstruct


def _detect(c, source, i):
    from ..tracks.detection import detect

    with scan(c, {i: source}, i) as im:
        return detect(im, c)


def _finish(pred, image, track):
    candidates = list(reconstruct(pred))
    features = extract_features(pred, candidates, image, track)
    return [
        item | {"features": stats}
        for item, stats in zip(candidates, features, strict=True)
    ]


def _windows(pool, model, im, i, image, tracks, jobs, workers, threshold, amp):
    from .tracks import stream

    lookup = {t["track_id"]: t for t in tracks}
    queue = deque()
    for pred in stream(model, i, im, jobs, threshold=threshold, amp=amp):
        queue.append(pool.submit(_finish, pred, image, lookup[pred["track_id"]]))
        if len(queue) >= workers + 1:
            yield from queue.popleft().result()
    while queue:
        yield from queue.popleft().result()


def read_well(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def generate(
    model,
    c,
    ids,
    output,
    *,
    run_id,
    annotations=None,
    saved=None,
    workers=2,
    detectors=1,
    threshold=0.1,
    amp=True,
    secondary="fallback",
    previous=None,
    sample=None,
):
    """Use a unique run_id per checkpoint/data version. annotations maps IDs to zone rows.
    saved maps IDs to (image features, track records). Test needs neither input.
    """
    from .tracks import plan

    # Zone eligibility and vertical sampling are independent for evaluation.
    if sample is None:
        sample = annotations is not None

    if workers < 1 or detectors < 1 or len(ids) != len(set(ids)):
        raise ValueError("Use positive worker counts and unique IDs")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    spec = {
        "version": 1,
        "run": run_id,
        "sample": sample,
        "saved": saved is not None,
        "secondary": secondary,
        "threshold": threshold,
        "amp": amp,
    }
    pending = []
    for i in ids:
        if not i.isalnum():
            raise ValueError(i)
        dest = output / f"{i}.json.gz"
        old = Path(previous) / dest.name if previous else dest
        src = dest if dest.exists() else old
        if src.exists():
            row = read_well(src)
            if row["spec"] != spec or row["image_id"] != i:
                raise ValueError(
                    f"Incompatible cached well {src}. Use a separate output directory."
                )
            if src != dest:
                from shutil import copyfile

                tmp = dest.with_suffix(".tmp")
                copyfile(src, tmp)
                tmp.replace(dest)
        else:
            pending.append(i)
    print(f"{len(ids) - len(pending)} cached, {len(pending)} remaining", flush=True)
    if not pending:
        return
    files = index(c["scans"])
    missing = set(pending) - files.keys()
    if missing:
        raise FileNotFoundError(f"Missing scans {sorted(missing)[:5]}")
    ctx = mp.get_context("spawn")
    start = perf_counter()
    with (
        ProcessPoolExecutor(workers, mp_context=ctx) as post,
        ProcessPoolExecutor(detectors, mp_context=ctx) as pre,
    ):
        ready = {}

        def schedule(n):
            if saved is None and n < len(pending):
                key = pending[n]
                ready[key] = pre.submit(_detect, c, files[key], key)

        for k in range(detectors):
            schedule(k)
        for n, i in enumerate(pending):
            tick = perf_counter()
            image, tracks = saved[i] if saved is not None else ready.pop(i).result()
            schedule(n + detectors)
            with scan(c, files, i) as im:
                zones = (
                    None
                    if annotations is None
                    else [box for _, box in boxes(annotations[i], *im.size)]
                )
                jobs = plan(
                    tracks,
                    zones=zones,
                    sample=sample,
                    secondary=secondary,
                )
                candidates = list(
                    _windows(
                        post, model, im, i, image, tracks, jobs, workers, threshold, amp
                    )
                )
            row = {
                "spec": spec,
                "image_id": i,
                "windows": len(jobs),
                "candidates": candidates,
            }
            dest = output / f"{i}.json.gz"
            tmp = dest.with_suffix(".tmp")
            with gzip.open(tmp, "wt", compresslevel=1, encoding="utf8") as f:
                json.dump(
                    row,
                    f,
                    separators=(",", ":"),
                    allow_nan=False,
                    default=lambda v: v.item(),
                )
            tmp.replace(dest)
            now = perf_counter()
            avg = (now - start) / (n + 1)
            print(
                f"{n + 1}/{len(pending)} {i} {len(jobs)} windows {len(candidates)} curves "
                f"{now - tick:.1f}s mean {avg:.1f}s ETA {avg * (len(pending) - n - 1) / 3600:.2f}h",
                flush=True,
            )
