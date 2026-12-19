import math
import random


def windows(c, regions, keys, epoch=None, inference=False):
    if inference:
        epoch = None
    rng = random.Random(c["seed"] + (epoch or 0))
    h = c["window_height"]
    keys = list(keys)
    if epoch is not None:
        rng.shuffle(keys)
    result = []
    for key in keys:
        x, y, r, b = regions[key][0]
        length = b - y
        last = max(0, length - h)

        def start(f, last=last, length=length):
            return min(last, max(0, round(f * length - h / 2)))

        if inference:
            stride = h - c["inference_overlap"]
            if not 0 < stride <= h:
                raise ValueError("Invalid inference overlap")
            starts = [*range(0, last, stride), last]
        elif c["fixed_center"] is not None:
            starts = [start(c["fixed_center"])]
        elif length <= 5 * h:
            n = math.ceil(length / h)
            starts = [round(last * j / max(1, n - 1)) for j in range(n)]
        else:
            starts = []
            for a, d in zip(c["anchors"], c["train_jitter"], strict=True):
                pos = start(a + (rng.uniform(-d, d) if epoch is not None else 0))
                # Keep at least half a window between training starts.
                gap = h // 2 if epoch is not None else 0
                low = starts[-1] + gap if starts else 0
                starts.append(
                    max(
                        low,
                        min(pos, last - gap * (len(c["anchors"]) - len(starts) - 1)),
                    )
                )
        if epoch is not None:
            rng.shuffle(starts)
        result.extend((key, (x, y + s, r, min(b, y + s + h))) for s in starts)
    return result
