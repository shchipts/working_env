"""Numeric classifier inputs for a reconstructed track window. No label inputs."""

from colorsys import rgb_to_hsv

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import rankdata

IMAGE_FIELDS = (
    "image_width",
    "image_height",
    "image_aspect_ratio",
    "is_grayscale",
    "colored_fraction",
    "mean_saturation",
    "color_diversity",
    "lithology_photo_fraction",
    "text_like_fraction",
    "large_color_area_fraction",
)


def _geometry(points, origin, height):
    """Sample strokes by arc length and geometry by depth without crossing gaps."""
    pts = np.array([p if p is not None else (np.nan, np.nan) for p in points]) - origin
    trace = np.full(height, np.nan)
    samples = []
    length = vertical = turns = rows = 0
    longest = np.empty(0)
    for part in np.split(pts, np.flatnonzero(np.isnan(pts[:, 0]))):
        if len(part) and np.isnan(part[0, 0]):
            part = part[1:]
        if len(part) < 2:
            continue
        x, y = part.T
        depth = np.arange(int(y[0]), int(y[-1]) + 1)
        values = np.interp(depth, y, x)
        trace[depth] = values
        if len(values) > len(longest):
            longest = values
        rows += len(depth)
        turns += sum(
            len(find_peaks(sign * values, prominence=3)[0]) for sign in (-1, 1)
        )
        dx, dy = np.diff(part, axis=0).T
        ds = np.hypot(dx, dy)
        vertical += ds[np.abs(dx) <= 0.1 * dy].sum()
        s = np.r_[0, ds.cumsum()]
        length += s[-1]
        d = np.linspace(0, s[-1], min(2048, int(s[-1]) + 1))
        xx, yy = np.interp(d, s, x), np.interp(d, s, y)
        tx, ty = np.gradient(xx), np.gradient(yy)
        norm = np.maximum(np.hypot(tx, ty), 1e-6)
        samples.append((xx, yy, -ty / norm, tx / norm))
    spectrum = np.abs(np.fft.rfft(longest - longest.mean())) ** 2
    spectrum[:2] = 0
    peak = spectrum.argmax()
    features = {
        "amplitude_px": np.ptp(pts[np.isfinite(pts[:, 0]), 0]) / 2,
        "oscillations": turns / 2,
        "frequency": 800 * turns / rows,
        "periodicity": spectrum[peak] / max(spectrum.sum(), 1e-8),
        "period_rows": len(longest) / peak if peak else 0,
        "vertical_fraction": vertical / length,
        "gap_count": len(samples) - 1,
        "continuity": rows / (pts[-1, 1] - pts[0, 1] + 1),
        "row_coverage": rows / height,
        "length_px": length,
    }
    return trace, samples, features


def _stroke(rgb, mask, semantic, samples):
    """Estimate dominant ink and connected thickness across local normals."""
    x, y, nx, ny = np.concatenate(samples, axis=1)
    h, w = mask.shape
    offsets = np.arange(-5, 6)
    xx = np.rint(x[:, None] + nx[:, None] * offsets).astype(int)
    yy = np.rint(y[:, None] + ny[:, None] * offsets).astype(int)
    valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
    xx = xx.clip(0, w - 1)
    yy = yy.clip(0, h - 1)
    pixels = rgb[yy, xx].astype(np.int16)
    # Prefer strong colored ink near the path over gray grid crossings.
    strength = 255 - pixels.min(2) + np.ptp(pixels, axis=2) * 0.5
    strength[~valid] = -1000
    anchor = 3 + (strength[:, 3:8] - 25 * np.abs(offsets[3:8])).argmax(1)
    ix = np.arange(len(x))
    ink = pixels[ix, anchor]
    good = strength[ix, anchor] > 45
    if good.any():
        bins = (ink[good] // 32) @ [64, 8, 1]
        mode = np.bincount(bins).argmax()
        color = np.median(ink[good][bins == mode], axis=0)
    else:
        color = np.full(3, 255.0)
    match = (np.abs(pixels - color).max(2) <= 65) & (strength > 45)
    center = 3 + (match[:, 3:8] * 10 - np.abs(offsets[3:8])).argmax(1)
    visible = match[ix, center]
    left = np.where(~match & (offsets + 5 < center[:, None]), offsets + 5, -1).max(1)
    right = np.where(~match & (offsets + 5 > center[:, None]), offsets + 5, 11).min(1)
    widths = (right - left - 1)[visible]
    runs = []
    start = 0
    for part in samples:
        n = len(part[0])
        edges = np.flatnonzero(np.diff(np.r_[False, visible[start : start + n], False]))
        runs.extend(
            (edges[1::2] - edges[::2])
            * np.hypot(*np.diff(part[:2], axis=1)).sum()
            / (n - 1)
        )
        start += n
    duty = visible.mean()
    run = np.median(runs) if runs else 0
    style = (
        "unknown"
        if not runs
        else "solid"
        if duty >= 0.85
        else "dotted"
        if run <= 4
        else "dashed"
    )
    hue, sat, val = rgb_to_hsv(*(color / 255))
    pos = yy[:, 5], xx[:, 5]
    return {
        "red": color[0],
        "green": color[1],
        "blue": color[2],
        "hue": hue,
        "saturation": sat,
        "value": val,
        "dominant_color": int((color // 32) @ [64, 8, 1]),
        "thickness_px": np.median(widths) if widths.size else 0,
        "ink_fraction": duty,
        "median_ink_run_px": run,
        **{
            f"is_{k}": int(k == style) for k in ("solid", "dashed", "dotted", "unknown")
        },
        "mask_confidence": mask[pos].mean(),
        "semantic_confidence": semantic[pos].mean(),
    }


def _context(rows, traces):
    """Count near-identical proposals once while keeping every output candidate."""
    reps = []
    owner = {}
    for i in sorted(range(len(rows)), key=lambda i: -rows[i]["existence"]):
        for j in reps:
            delta = np.abs(traces[i] - traces[j])
            union = np.isfinite(traces[[i, j]]).any(axis=0).sum()
            if (delta <= 1).sum() >= 0.95 * union and rows[i]["dominant_color"] == rows[
                j
            ]["dominant_color"]:
                owner[i] = j
                break
        else:
            reps.append(i)
            owner[i] = i
    unique = [rows[i] for i in reps]
    shared = {
        "curve_count": len(reps),
        "color_count": len({r["dominant_color"] for r in unique}),
    }
    palette = ("red", "yellow", "green", "cyan", "blue", "magenta", "neutral")
    bins = [6 if r["saturation"] < 0.2 else int(r["hue"] * 6 + 0.5) % 6 for r in unique]
    for j, name in enumerate(palette):
        shared["track_fraction_" + name] = bins.count(j) / len(unique)
    for key in (
        "red",
        "green",
        "blue",
        "saturation",
        "thickness_px",
        "is_solid",
        "is_dashed",
        "is_dotted",
        "is_unknown",
    ):
        vals = [r[key] for r in unique]
        shared["track_mean_" + key] = np.mean(vals)
        if not key.startswith("is_"):
            shared["track_std_" + key] = np.std(vals)
    xr = rankdata(np.nanmedian(traces[reps], axis=1))
    fr = rankdata([r["frequency"] for r in unique])
    for k, i in enumerate(reps):
        d = np.abs(traces[reps] - traces[i])
        d[k] = np.inf
        nearest = np.where(np.isfinite(d), d, np.inf).min(axis=0)
        valid = nearest[np.isfinite(nearest)]
        context = {
            **shared,
            "median_x_rank": xr[k],
            "frequency_rank": fr[k],
            "nearest_curve_distance": np.median(valid) if valid.size else -1,
            "overlap_with_other_curves": (nearest <= 4).sum()
            / np.isfinite(traces[i]).sum(),
        }
        for j, rep in owner.items():
            if rep == i:
                rows[j].update(context)


def extract_features(prediction, candidates, image, track):
    """Return one flat numeric dict per candidate in input order. Keep IDs separate."""
    rows = []
    traces = []
    for candidate in candidates:
        j = candidate["mask_index"]
        mask = prediction["masks"][j]
        trace, samples, stats = _geometry(
            candidate["points"], prediction["bbox"][:2], len(mask)
        )
        traces.append(trace)
        rows.append(
            {
                **stats,
                **_stroke(prediction["rgb"], mask, prediction["semantic"], samples),
                "existence": candidate["existence"],
                **{"image_" + k.removeprefix("image_"): image[k] for k in IMAGE_FIELDS},
                "independent_tracks": image["max_simultaneous_tracks"],
                "relative_horizontal_rank": track["relative_horizontal_rank"],
                **{f"query_{a}": v for a, v in enumerate(prediction["embeddings"][j])},
                **{f"pooled_{a}": v for a, v in enumerate(prediction["mean"][j])},
            }
        )
    if rows:
        _context(rows, np.stack(traces))
    return [{k: float(v) for k, v in row.items()} for row in rows]
