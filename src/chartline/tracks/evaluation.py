"""Geometry proxies for track readiness. Does not compute Curve-PQ."""

import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd

from .reader import records, selected

HEIGHT = 1600
METRICS = ["coverage", "containment", "contained", "missed", "fragmented"]


def sample(curve):
    """Arc-length sampling at one pixel, restarting at explicit gaps."""
    pts = []
    for p in [*curve, None]:
        if p is not None:
            pts.append(p)
            continue
        if len(pts) > 1:
            xy = np.asarray(pts, float)
            d = np.r_[0, np.hypot(*np.diff(xy, axis=0).T).cumsum()]
            steps = np.append(np.arange(0.0, d[-1]), d[-1])
            yield np.interp(steps, d, xy[:, 0]), np.interp(steps, d, xy[:, 1])
        pts = []


def inside(x, y, rect):
    l, t, r, b = rect
    return (x >= l) & (x < r) & (y >= t) & (y < b)


def tracks_for(c):
    df = pd.read_csv(
        c["output_dir"] / "tracks.csv", dtype={"image_id": str}, keep_default_na=False
    )
    return {i: g.to_dict("records") for i, g in df.groupby("image_id")}


def rect(t):
    return t["left"], t["top"], t["right"], t["bottom"]


def scope_boxes(i, zones, selection):
    yield "all", "", list(zones.values())
    styles = defaultdict(list)
    for z, box in zones.items():
        if (i, z) in selection:
            styles[selection[i, z]].append(box)
    if styles:
        yield "selected", "", [r for group in styles.values() for r in group]
        for style, group in styles.items():
            yield "style", style, group


def curve_windows(curve, rects):
    """Clip each part to each inclusive window-zone union before filtering runs."""
    windows = defaultdict(list)
    for x, y in sample(curve):
        order = np.argsort(y, kind="stable")
        depth = y[order]
        for k in range(
            math.ceil(depth[0] / HEIGHT) - 1, math.floor(depth[-1] / HEIGHT) + 1
        ):
            lo, hi = k * HEIGHT, (k + 1) * HEIGHT
            zones = [
                (l, r, max(t, lo), min(b, hi))
                for l, t, r, b in rects
                if min(b, hi) > max(t, lo)
            ]
            if not zones:
                continue
            idx = np.sort(
                order[depth.searchsorted(lo) : depth.searchsorted(hi, side="right")]
            )
            if len(idx) < 50:
                continue
            u, v = x[idx], y[idx]
            valid = np.zeros(len(idx), bool)
            for l, r, t, b in zones:
                valid |= (u >= l) & (u <= r) & (v >= t) & (v <= b)
            # Going outside the window breaks a run even when both ends are inside.
            kept = idx[valid]
            if len(kept) < 50:
                continue
            for segment in np.split(kept, np.flatnonzero(np.diff(kept) != 1) + 1):
                if len(segment) >= 50:
                    windows[k].append((x[segment], y[segment]))
    for k, chunks in sorted(windows.items()):
        yield k, *[np.concatenate(v) for v in zip(*chunks)]


def measure(i, row, tracks, selection):
    zones = dict(enumerate(json.loads(row["zone"])))
    curves = json.loads(row["curves"])
    for scope, style, rects in scope_boxes(i, zones, selection):
        counts = defaultdict(int)
        rows = []
        for idx, curve in enumerate(curves):
            for win, x, y in curve_windows(curve, rects):
                union = np.zeros(len(x), bool)
                best = 0
                for level in ["primary", "combined"]:
                    for t in tracks:
                        if t["is_primary"] != (level == "primary"):
                            continue
                        if (
                            t["bottom"] <= win * HEIGHT
                            or t["top"] >= (win + 1) * HEIGHT
                        ):
                            continue
                        hit = inside(x, y, rect(t))
                        if hit.any():
                            counts[win, t["track_id"]] += 1
                            union |= hit
                            best = max(best, hit.mean())
                    covered = union.mean()
                    rows.append(
                        {
                            "image_id": i,
                            "scope": scope,
                            "visual_style": style,
                            "candidates": level,
                            "curve_id": idx,
                            "window": win,
                            "y_start": win * HEIGHT,
                            "points": len(x),
                            "coverage": covered,
                            "containment": best,
                            "contained": int(best >= 0.95),
                            "missed": int(best < 0.5),
                            "fragmented": int(covered >= 0.98 and best < 0.95),
                        }
                    )
        for rec in rows:
            rec["max_curves_in_crop"] = max(
                (
                    counts[rec["window"], t["track_id"]]
                    for t in tracks
                    if rec["candidates"] == "combined" or t["is_primary"]
                ),
                default=0,
            )
        yield from rows


def evaluate(c):
    folder = c["output_dir"]
    out = folder / "evaluation"
    out.mkdir(exist_ok=True)
    tracks = tracks_for(c)
    images = pd.read_csv(
        folder / "image_features.csv", dtype={"image_id": str}, keep_default_na=False
    ).set_index("image_id")
    selection = selected(c)
    per_curve = out / "by_curve.csv"
    wrote = False
    for n, (i, row) in enumerate(records(c), 1):
        if i not in images.index:
            raise ValueError(f"Run notebook 10 first for {i}")
        frame = pd.DataFrame(measure(i, row, tracks.get(i, []), selection))
        if not frame.empty:
            frame.to_csv(
                per_curve, index=False, mode="a" if wrote else "w", header=not wrote
            )
            wrote = True
        if n % 10 == 0 or n == 1:
            print(n, i, flush=True)
    if not wrote:
        raise ValueError("No eligible curve windows in this selection")
    curves = pd.read_csv(
        per_curve, dtype={"image_id": str, "visual_style": str}, keep_default_na=False
    )
    keys = ["scope", "visual_style", "candidates"]
    by = keys + ["image_id"]
    win = (
        curves.groupby(by + ["window"])
        .agg(
            **{k: (k, "mean") for k in METRICS},
            max_curves=("max_curves_in_crop", "max"),
            curve_windows=("curve_id", "size"),
        )
        .reset_index()
    )
    win["over_capacity"] = (win.max_curves > 20).astype(int)
    wells = (
        win.groupby(by)
        .agg(
            **{k: (k, "mean") for k in METRICS + ["over_capacity"]},
            windows=("window", "size"),
            curve_windows=("curve_windows", "sum"),
            max_curves=("max_curves", "max"),
        )
        .reset_index()
    )
    wells["zero_coverage"] = (wells.coverage == 0).astype(int)
    summary = (
        wells.groupby(keys)
        .agg(
            **{k: (k, "mean") for k in METRICS + ["over_capacity"]},
            wells=("image_id", "size"),
            windows=("windows", "sum"),
            curve_windows=("curve_windows", "sum"),
            max_curves=("max_curves", "max"),
            zero_coverage=("zero_coverage", "sum"),
        )
        .reset_index()
    )
    result = summary[summary.scope != "style"]
    for name, df in [
        ("summary", result),
        ("by_style", summary[summary.scope == "style"]),
        ("by_image", wells),
        (
            "failures",
            curves[curves.contained == 0].sort_values(["containment", "coverage"]),
        ),
    ]:
        df.to_csv(out / (name + ".csv"), index=False)
    return result
