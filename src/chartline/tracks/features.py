"""Descriptive statistics from regularly sampled native pixels and tiles."""

import itertools

import numpy as np


def color(rgb):
    p = rgb.reshape(-1, 3)
    hi = p.max(1)
    delta = hi - p.min(1)
    fraction = float(np.mean(delta > 24))
    palette = np.unique((p // 32).astype(int) @ [64, 8, 1])
    return {
        "is_grayscale": fraction < 0.001,
        "colored_fraction": fraction,
        "mean_saturation": float(np.mean(delta / np.maximum(hi, 1))),
        "color_diversity": len(palette),
    }


def content(rgb):
    # Tile proxies only. Persistent high-entropy columns suggest lithology strips.
    h, w = rgb.shape[:2]
    size = min(16, h, w)
    a = rgb[: h // size * size, : w // size * size].astype(float)
    gray = a.mean(2)

    def tiles(x):
        return (
            x.reshape(h // size, size, w // size, size)
            .transpose(0, 2, 1, 3)
            .reshape(h // size, w // size, -1)
        )

    g = tiles(gray)
    bins = (g // 16).astype(int)
    hist = (
        np.bincount(
            (
                bins + 16 * np.arange(np.prod(g.shape[:2])).reshape(*g.shape[:2], 1)
            ).ravel(),
            minlength=16 * np.prod(g.shape[:2]),
        ).reshape(*g.shape[:2], 16)
        / g.shape[-1]
    )
    entropy = -(hist * np.log2(hist.clip(1e-10))).sum(2)
    textured = entropy > 2.3
    photo = (textured.mean(0) > 0.55) & (g.mean(2).mean(0) < 210)
    ink = (g < 180).mean(2)
    filled = tiles(np.ptp(a, axis=2) > 28).mean(2) > 0.65
    return {
        "mean_entropy": entropy.mean(),
        "texture_fraction": textured.mean(),
        "large_color_area_fraction": filled.mean(),
        "lithology_photo_fraction": photo.mean(),
        "text_like_fraction": ((ink > 0.09) & (ink < 0.45) & ~textured).mean(),
        "blank_fraction": (g.min(2) > 240).mean(),
    }


def summarize(im, tracks, rgb, band_height):
    h, w = im.height, im.width
    # Coalesce staggered band boundaries for layout statistics only.
    # Preserve the overlapping inference crops for recall.
    bounds = {0: 0, h: h}
    edges = sorted(
        {
            x
            for t in tracks
            if t["is_primary"]
            for x in (t["top"], t["bottom"])
            if 0 < x < h
        }
    )
    while edges:
        group = []
        for x in edges:
            if x - edges[0] > 1.5 * band_height or any(
                t["is_primary"] and t["top"] in group and t["bottom"] == x
                for t in tracks
            ):
                break
            group.append(x)
        center = int(np.median(group))
        bounds.update({x: center for x in group})
        edges = edges[len(group) :]
    edges = sorted(
        {0, h, *[x for t in tracks for x in (t["top"], t["bottom"])], *bounds.values()}
    )
    counts = []
    areas = [0, 0]
    sections = 0
    last = None
    for y, b in itertools.pairwise(edges):
        active = [t for t in tracks if t["top"] <= y < t["bottom"]]
        raw = [t for t in active if t["is_primary"]]
        main = sorted(
            [
                t
                for t in tracks
                if t["is_primary"] and bounds[t["top"]] <= y < bounds[t["bottom"]]
            ],
            key=lambda t: t["left"],
        )

        ids = [t["track_id"] for t in main]
        if ids and ids != last:
            sections += 1
        last = ids
        counts.append((len(main), b - y))
        for t in active:
            rank = sum(u["left"] + u["right"] < t["left"] + t["right"] for u in main)
            if b - y > t.get("_span", 0):
                t.update(
                    _span=b - y,
                    section_id=sections - 1 if main else -1,
                    horizontal_rank=rank,
                    relative_horizontal_rank=rank / max(1, len(main) - int(t in main)),
                    n_simultaneous_tracks=len(main),
                    n_neighboring_tracks=len(main) - int(t in main),
                )
        for j, group in enumerate([raw, active]):
            end = 0
            for t in sorted(group, key=lambda t: t["left"]):
                areas[j] += (b - y) * max(0, t["right"] - max(end, t["left"]))
                end = max(end, t["right"])
    for t in tracks:
        t.pop("_span")
        part = rgb[
            t["top"] // 8 : (t["bottom"] + 7) // 8,
            t["left"] // 4 : (t["right"] + 3) // 4,
        ]
        t.update(color(part))
    for t in tracks:
        t["inference_windows"] = (t["bottom"] - 1) // 1600 - t["top"] // 1600 + 1
    n = sum(t["is_primary"] for t in tracks)
    scores = [t["track_score"] for t in tracks] or [0]
    cum = 0
    for median, length in sorted(counts):
        cum += length
        if cum >= h / 2:
            break
    return dict(
        image_width=w,
        image_height=h,
        image_aspect_ratio=w / h,
        **color(rgb),
        **content(rgb),
        n_sections=sections,
        n_primary_tracks=n,
        n_secondary_tracks=len(tracks) - n,
        n_total_candidates=len(tracks),
        max_simultaneous_tracks=max(counts)[0],
        median_simultaneous_tracks=median,
        primary_track_area_fraction=areas[0] / (w * h),
        candidate_area_fraction=areas[1] / (w * h),
        primary_inference_windows=sum(
            t["inference_windows"] for t in tracks if t["is_primary"]
        ),
        total_inference_windows=sum(t["inference_windows"] for t in tracks),
        primary_compute_ratio=sum(
            t["width"] * t["height"] for t in tracks if t["is_primary"]
        )
        / (w * h),
        total_compute_ratio=sum(t["width"] * t["height"] for t in tracks) / (w * h),
        mean_track_score=np.mean(scores),
        min_track_score=min(scores),
    )
