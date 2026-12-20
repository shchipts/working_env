"""Inspect a native source band with crops, zones and annotation coverage."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .evaluation import HEIGHT, curve_windows, inside, rect, tracks_for
from .reader import crop, index, records, scan


def show(
    c, image_id, y_start=0, height=HEIGHT, secondary=True, annotations=True, save=False
):
    tracks = tracks_for(c).get(image_id, [])
    if not secondary:
        tracks = [t for t in tracks if t["is_primary"]]
    row = next(records(dict(c, mode="debug", image_ids=[image_id])))[1]
    with scan(c, index(c["scans"]), image_id) as im:
        w, h = im.size
        y = int(y_start)
        b = min(y + height, h)
        if not 0 <= y < b:
            raise ValueError(f"Select a start row in [0,{h})")
        band = crop(im, y, b)
    fig, ax = plt.subplots(figsize=(16, 10), layout="constrained")
    ax.imshow(band, extent=(0, w, b, y))

    def mark(box, color, label, style):
        l, t, r, d = box
        if d <= y or t >= b:
            return
        ax.add_patch(
            Rectangle((l, t), r - l, d - t, fill=False, edgecolor=color, ls=style, lw=2)
        )
        ax.text(
            l + 2,
            max(y, t) + height * (0.06 if style == "--" else 0.025),
            label,
            color=color,
            backgroundcolor="white",
        )

    for t in tracks:
        mark(
            rect(t),
            "green" if t["is_primary"] else "darkorange",
            f"T{t['track_id']}",
            "-",
        )
    if annotations:
        zones = dict(enumerate(json.loads(row["zone"])))
        for z, box in zones.items():
            mark(box, "royalblue", f"Z{z}", "--")
        for curve in json.loads(row["curves"]):
            for win, x, v in curve_windows(curve, list(zones.values())):
                if win * HEIGHT >= b or (win + 1) * HEIGHT <= y:
                    continue
                view = (v >= y) & (v < b)
                if not view.any():
                    continue
                xx, vv = x[view], v[view]
                hits = [
                    inside(x, v, rect(t))
                    for t in tracks
                    if t["top"] < (win + 1) * HEIGHT and t["bottom"] > win * HEIGHT
                ]
                covered = np.any(hits, axis=0) if hits else np.zeros(len(x), bool)
                split = (
                    covered.mean() >= 0.98
                    and max((a.mean() for a in hits), default=0) < 0.95
                )
                ax.scatter(
                    xx,
                    vv,
                    c=np.where(
                        covered[view], "purple" if split else "deepskyblue", "red"
                    ),
                    s=1,
                )
    ax.set(
        xlim=(0, w),
        ylim=(b, y),
        title=f"{image_id} · primary green / secondary orange / zones blue / uncovered red / split pieces purple",
    )
    if save:
        dest = c["output_dir"] / "visualizations" / image_id
        dest.mkdir(exist_ok=True, parents=True)
        fig.savefig(dest / f"{y}.png", dpi=150)
    plt.show()
