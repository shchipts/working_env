"""Band detection, vertical association and resumable per-image processing."""

import hashlib
import json
from time import perf_counter, sleep

import numpy as np
import pandas as pd

from .boundaries import candidates
from .features import summarize
from .reader import boxes, crop, index, records, scan


def assemble(bands, c, w, h):
    groups = []
    # Greedy association by horizontal overlap. Bridge brief interruptions.
    for j, (y, b, found) in enumerate(bands):
        for a, r, method, score, primary in found:
            matches = []
            for idx, g in enumerate(groups):
                k, l, u, *_ = g[-1]
                if not 0 < j - k <= c["persistence"] or g[-1][3] != method:
                    continue
                overlap = (min(u, r) - max(a, l)) / (max(u, r) - min(a, l))
                if overlap > 0.73:
                    matches.append((overlap, idx))
            if matches:
                g = groups[max(matches)[1]]
            else:
                g = []
                groups.append(g)
            g.append((j, a, r, method, score, primary))
    tracks = []
    for g in groups:
        j, a, r, method, *_ = g[0]
        top = bands[j][0]
        bottom = bands[g[-1][0]][1]
        persistent = len(g) >= min(len(bands), c["persistence"])
        primary = bool(
            persistent
            and np.mean([x[5] for x in g]) >= 0.5
            and (bottom - top >= c["min_height"] or h < c["min_height"])
        )
        if not primary and not c["alternatives"]:
            continue
        if method in ("split", "merged") and not persistent:
            continue
        left = max(0, int(np.median([x[1] for x in g])) - c["margin"])
        right = min(w, int(np.median([x[2] for x in g])) + c["margin"])
        tracks.append(
            {
                "track_id": len(tracks),
                "left": left,
                "right": right,
                "top": top,
                "bottom": bottom,
                "width": right - left,
                "height": bottom - top,
                "track_score": float(np.mean([x[4] for x in g])),
                "detection_method": method,
                "is_primary": primary,
                "is_secondary": not primary,
            }
        )
    return tracks


def detect(im, c):
    h, w = im.height, im.width
    last = max(0, h - c["band_height"])
    sample = np.empty(((h + 7) // 8, (w + 3) // 4, 3), dtype="u1")
    bands = []
    for y in [*range(0, last, c["stride"]), last]:
        b = min(y + c["band_height"], h)
        rgb = crop(im, y, b)
        sample[(y + 7) // 8 : (b + 7) // 8] = rgb[-y % 8 :: 8, ::4]
        bands.append((y, b, candidates(rgb, c)))
    tracks = assemble(bands, c, w, h)
    return summarize(im, tracks, sample, c["band_height"]), tracks


def mapping(tracks, zones):
    for t in tracks:
        for z, (l, y, r, b) in zones:
            area = max(0, min(t["right"], r) - max(t["left"], l)) * max(
                0, min(t["bottom"], b) - max(t["top"], y)
            )
            if area:
                yield {
                    "track_id": t["track_id"],
                    "zone_id": z,
                    "intersection_area": area,
                    "zone_fraction": area / ((r - l) * (b - y)),
                    "track_fraction": area / (t["width"] * t["height"]),
                }


def _scan_plan(c):
    """Close the CSV before processing scans, retaining only IDs and zone data."""
    for attempt in range(3):
        try:
            return [(i, {"zone": row["zone"]}) for i, row in records(c)]
        except PermissionError as exc:
            if attempt == 2:
                path = exc.filename or c["annotations"]
                raise PermissionError(
                    f"Cannot read {path}. Check CSV access and close any application "
                    "locking the file, then rerun process(c, resume=True)."
                ) from exc
            sleep(attempt + 1)


def process(c, resume=True):
    out = c["output_dir"]
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    files = index(c["scans"])
    tables = {"image_features": [], "tracks": [], "track_zone_mapping": []}
    for n, (i, row) in enumerate(_scan_plan(c), 1):
        if i not in files:
            raise FileNotFoundError(f"{i}.tif under {c['scans']}")
        start = perf_counter()
        stamp = (c["scans"] if c["scans"].is_file() else files[i]).stat().st_mtime_ns
        key = hashlib.sha256(str((c, stamp, i, row["zone"])).encode()).hexdigest()
        dest = cache / (key + ".json")
        if resume and dest.exists():
            result = json.loads(dest.read_text())
        else:
            with scan(c, files, i) as im:
                features, tracks = detect(im, c)
                links = list(mapping(tracks, list(boxes(row, *im.size))))
            features["seconds"] = perf_counter() - start
            result = {
                "image_features": [features],
                "tracks": tracks,
                "track_zone_mapping": links,
            }
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(result, default=lambda v: v.item()))
            temp.replace(dest)
        for k, items in result.items():
            tables[k].extend(dict(image_id=i, **v) for v in items)
        print(
            n,
            i,
            len(result["tracks"]),
            "candidates",
            round(perf_counter() - start, 2),
            "s",
            flush=True,
        )
    if not tables["image_features"]:
        raise ValueError("No matching images")
    for k, data in tables.items():
        df = pd.DataFrame(data)
        if df.empty:
            df = pd.DataFrame(columns=["image_id", "track_id"])
        df.to_csv(out / (k + ".csv"), index=False)
    return pd.DataFrame(tables["image_features"])
