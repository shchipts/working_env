import numpy as np
from PIL import Image, ImageDraw


def rasterize(c, region, box):
    """Draw straight segments directly, preserving gaps and original indices."""
    (left, _, right, _), curves = region
    x, y, r, b = box
    ids, masks, wraps = [], [], []
    for idx, curve in enumerate(curves):
        canvas = Image.new("L", (r - x, b - y))
        draw = ImageDraw.Draw(canvas)
        prev = None
        for pt in curve:
            if pt is None:
                prev = None
                continue
            u, v = pt
            if prev is not None:
                a, d = prev
                if (
                    max(d, v) >= y
                    and min(d, v) < b
                    and max(a, u) >= x
                    and min(a, u) < r
                ):
                    fraction = c["wrap_fraction"]
                    if (
                        fraction
                        and abs(u - a) >= fraction * (right - left)
                        and abs(v - d) <= c["wrap_max_dy"]
                        and left <= min(a, u)
                        and max(a, u) <= right
                    ):
                        wraps.append((idx, prev, pt))
                    else:
                        draw.line(
                            (round(a - x), round(d - y), round(u - x), round(v - y)),
                            1,
                            c["mask_width"],
                        )
            if x <= u < r and y <= v < b:
                draw.point((round(u - x), round(v - y)), 1)
            prev = pt
        if canvas.getbbox():
            ids.append(idx)
            masks.append(np.asarray(canvas))
    if len(ids) > c["queries"]:
        raise ValueError(f"{len(ids)} curves exceed query capacity")
    return (
        np.stack(masks) if masks else np.zeros((0, b - y, r - x), np.uint8),
        ids,
        wraps,
    )
