"""Exploratory geometry from annotation CSVs. No TIFFs or checkpoints required."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .reader import rows, selection_plan
from .sampling import windows


def _trace(curve, box, c):
    """One representative x per pixel row. Preserve gaps and flag likely wraps."""
    left, top, right, bottom = box
    x = np.full(bottom - top, np.nan)
    points = np.asarray(
        [p if p is not None else (np.nan, np.nan) for p in curve], dtype=float
    ).reshape(-1, 2)
    if not len(points):
        return x, 0, []
    u, v = points.T
    valid = (u >= left) & (u < right) & (v >= top) & (v < bottom)
    x[v[valid].astype(int) - top] = u[valid]
    a, b = u[:-1], u[1:]
    y, z = v[:-1], v[1:]
    fraction = c.get("wrap_fraction")
    wraps = (
        (np.abs(a - b) >= (fraction or np.inf) * (right - left))
        & (np.abs(y - z) <= c["wrap_max_dy"])
        & (np.minimum(a, b) >= left)
        & (np.maximum(a, b) <= right)
    )
    use = (
        ~wraps
        & (np.maximum(y, z) >= top)
        & (np.minimum(y, z) < bottom)
        & (np.maximum(a, b) >= left)
        & (np.minimum(a, b) < right)
    )
    # Fast path for ordinary, depth-ordered trajectories.
    if len(v) > 1 and np.all(np.diff(v) > 0) and not wraps.any():
        start = max(top, int(np.ceil(v[0])))
        stop = min(bottom, int(np.floor(v[-1])) + 1)
        if stop > start:
            t = np.arange(start, stop)
            values = np.interp(t, v, u)
            inside = (values >= left) & (values < right)
            x[t[inside] - top] = values[inside]
        return x, 0, []
    for j in np.flatnonzero(use):
        if y[j] == z[j]:
            x[int(y[j]) - top] = np.clip(b[j], left, right - 1)
            continue
        lo = max(top, int(np.ceil(min(y[j], z[j]))))
        hi = min(bottom, int(np.floor(max(y[j], z[j]))) + 1)
        if hi <= lo + 1 and valid[j] and valid[j + 1]:
            continue
        t = np.arange(lo, hi)
        values = a[j] + (b[j] - a[j]) * ((t - y[j]) / (z[j] - y[j]))
        inside = (values >= left) & (values < right)
        x[t[inside] - top] = values[inside]
    # Break adjacency at a wrap even when both endpoint rows are occupied.
    cuts = np.maximum(y[wraps], z[wraps])
    cuts = np.r_[cuts, z[~np.isfinite(y) & np.isfinite(z)]]
    breaks = cuts[(cuts >= top) & (cuts < bottom)].astype(int) - top
    return (
        x,
        int((wraps & (np.maximum(y, z) >= top) & (np.minimum(y, z) < bottom)).sum()),
        breaks,
    )


def _geometry(traces, breaks):
    nearest = np.full_like(traces, np.inf)
    angles = []
    crossings = 0
    for i, j in combinations(range(len(traces)), 2):
        a, b = traces[i], traces[j]
        delta = a - b
        gap = np.where(np.isfinite(delta), np.abs(delta), np.inf)
        for k in (i, j):
            np.minimum(nearest[k], gap, out=nearest[k])
        # Exact ties may span multiple rows. Count only an exchange of sides.
        delta[breaks[i]] = np.nan
        delta[breaks[j]] = np.nan
        idx = np.flatnonzero(delta != 0)  # NaNs break runs across missing rows
        swap = delta[idx[:-1]] * delta[idx[1:]] < 0
        crossings += int(swap.sum())
        lo = np.maximum(0, idx[:-1][swap] - 5)
        hi = np.minimum(len(a) - 1, idx[1:][swap] + 5)
        missing = np.r_[0, np.cumsum(~np.isfinite(delta))]
        ok = missing[hi + 1] == missing[lo]
        lo, hi = lo[ok], hi[ok]
        theta = np.abs(
            np.arctan2(a[hi] - a[lo], hi - lo) - np.arctan2(b[hi] - b[lo], hi - lo)
        )
        angles.extend(np.degrees(np.minimum(theta, np.pi - theta)))
    distances = nearest[np.isfinite(traces)]
    paired = distances[np.isfinite(distances)]
    return dict(
        median_gap_px=np.median(paired) if paired.size else np.nan,
        **{
            f"within_{d}px": np.mean(distances <= d) if distances.size else np.nan
            for d in (0, 4, 8, 16)
        },
        crossings=crossings,
        angles_measured=len(angles),
        median_angle_deg=np.median(angles) if angles else np.nan,
        small_angle_fraction=np.mean(np.array(angles) < 30) if angles else np.nan,
    )


def _zone(key, plan, box, curves, c):
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        raise ValueError(f"{key}: invalid box {box}")
    traces, wraps, breaks = {}, 0, []
    for idx, curve in enumerate(curves):
        x, jumps, cuts = _trace(curve, box, c)
        if np.isfinite(x).any():
            traces[idx] = x
            wraps += jumps
            breaks.append(cuts)
    part, style = plan[key]
    base = dict(image_id=key[0], zone_id=key[1], visual_style=style, split=part)
    tiles = []
    for _, (_, y, _, end) in windows(c, {key: (box, curves)}, [key]):
        count = sum(np.isfinite(x[y - top : end - top]).any() for x in traces.values())
        tiles.append(dict(**base, y_start=y, y_end=end, n_curves=count))
    values = np.asarray(list(traces.values())).reshape(len(traces), bottom - top)
    stats = _geometry(values, breaks)
    spans, rates = [], []
    for x, cuts in zip(traces.values(), breaks):
        spans.append((np.nanmax(x) - np.nanmin(x)) / (right - left))
        present = np.isfinite(x)
        present[cuts] = False
        edges = np.flatnonzero(np.diff(np.r_[False, present, False]))
        peaks = sum(
            len(find_peaks(x[start:stop], prominence=4)[0])
            for start, stop in edges.reshape(-1, 2)
        )
        if present.sum() >= 100:
            rates.append(1600 * peaks / present.sum())
    stats["mean_span_fraction"] = np.mean(spans) if spans else np.nan
    stats["peaks_per_1600"] = np.mean(rates) if rates else np.nan
    zone = dict(
        **base,
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        n_curves=len(traces),
        windows=len(tiles),
        wrap_candidates=wraps,
        crossings_per_1600=stats["crossings"] * 1600 / (bottom - top),
        **stats,
    )
    return zone, tiles, set(traces)


def _overlap(image, zones):
    for (a, ids), (b, other) in combinations(zones, 2):
        if a["split"] == b["split"]:
            continue
        if a["split"] == "val":
            a, b = b, a
        w = min(a["right"], b["right"]) - max(a["left"], b["left"])
        h = min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])
        yield dict(
            image_id=image,
            train_zone=a["zone_id"],
            val_zone=b["zone_id"],
            overlap_px=max(0, w) * max(0, h),
            shared_curve_ids=len(ids & other),
        )


def analyze(c, output, expected=336, allow_partial=False):
    """Stream images one at a time. Return and export four DataFrames."""
    plan = selection_plan(dict(c, expected_zones=None))
    if expected and len(plan) != expected:
        raise ValueError(
            f"Expected {expected} zones, found {len(plan)}. Check selection."
        )
    pending = {}
    for key in plan:
        pending.setdefault(key[0], []).append(key)
    zones, tiles, pairs = [], [], []
    for path in sorted(Path(c["data_dir"]).glob(c["annotations"])):
        print("Reading", path.name, flush=True)
        for row in rows(path):
            image = row["id"].strip()
            if image not in pending:
                continue
            boxes, curves = json.loads(row["zone"]), json.loads(row["curves"])
            local = []
            for key in pending.pop(image):
                box = tuple(map(int, boxes[key[1]]))
                zone, samples, ids = _zone(key, plan, box, curves, c)
                zones.append(zone)
                tiles.extend(samples)
                local.append((zone, ids))
            pairs.extend(_overlap(image, local))
        if not pending:
            break
    if allow_partial:
        report = Path(output) / "missing_zones.csv"
        report.parent.mkdir(parents=True, exist_ok=True)
        missing = [(*key, *plan[key]) for keys in pending.values() for key in keys]
        pd.DataFrame(missing, columns=["image_id", "zone_id", "split", "visual_style"]).to_csv(
            report, index=False
        )
        print(f"Matched {len(zones)} of {len(plan)} selected zones. Missing {len(missing)}. See {report}")
    if pending and (not allow_partial or not zones):
        raise ValueError(
            f"Missing annotations for {len(pending)} images: {list(pending)[:10]}"
        )
    z, w = pd.DataFrame(zones), pd.DataFrame(tiles)
    pairs = pd.DataFrame(
        pairs,
        columns=[
            "image_id",
            "train_zone",
            "val_zone",
            "overlap_px",
            "shared_curve_ids",
        ],
    )
    z["shared_image"] = z.image_id.isin(pairs.image_id)
    summary = (
        z.groupby(["split", "visual_style"])
        .agg(
            zones=("zone_id", "size"),
            images=("image_id", "nunique"),
            windows=("windows", "sum"),
            mean_curves=("n_curves", "mean"),
            max_curves=("n_curves", "max"),
            median_zone_gap_px=("median_gap_px", "median"),
            within_4px=("within_4px", "mean"),
            within_8px=("within_8px", "mean"),
            within_16px=("within_16px", "mean"),
            crossings_per_1600=("crossings_per_1600", "mean"),
            small_angle_fraction=("small_angle_fraction", "mean"),
            peaks_per_1600=("peaks_per_1600", "mean"),
            mean_span_fraction=("mean_span_fraction", "mean"),
        )
        .reset_index()
    )
    summary["window_share"] = summary.windows / summary.groupby(
        "split"
    ).windows.transform("sum")
    tables = dict(zones=z, windows=w, styles=summary, split_pairs=pairs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.6g")
    return tables
