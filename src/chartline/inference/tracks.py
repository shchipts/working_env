"""Stream native-resolution track predictions, one aligned crop at a time."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..tracks.reader import crop
from ..training.checkpoint import load_model

HEIGHT = 1600


def load_checkpoint(path, device=None):
    path = Path(path)
    return load_model(
        {
            "output_dir": path.parent,
            "run": "",
            "device": device or ("cuda" if torch.cuda.is_available() else "cpu"),
        },
        path.stem,
    )


def _covered(box, primary):
    """Check coverage by the union of primary rectangles, including section changes."""
    l, t, r, b = box
    cuts = sorted({t, b} | {y for _, a, _, z in primary for y in (a, z) if t < y < b})
    for y in cuts[:-1]:
        edge = l
        for x, a, right, z in primary:
            if a <= y < z and x <= edge:
                edge = max(edge, right)
        if edge < r:
            return False
    return True


def plan(tracks, *, zones=None, sample=False, secondary="fallback"):
    """One well. Pass clipped zone rectangles only for classifier training."""
    if secondary not in ("fallback", "all", "none"):
        raise ValueError(secondary)
    if zones is not None:
        zones = list(zones)
    primary = sorted(
        (t["left"], t["top"], t["right"], t["bottom"])
        for t in tracks
        if t["is_primary"]
    )
    jobs = defaultdict(list)
    for t in tracks:
        l, a, r, b = (int(t[k]) for k in ("left", "top", "right", "bottom"))
        for y in range(a // HEIGHT * HEIGHT, b, HEIGHT):
            top, end = max(a, y), min(b, y + HEIGHT)
            box = (l, top, r, end)
            if not t["is_primary"] and (
                secondary == "none"
                or (secondary == "fallback" and _covered(box, primary))
            ):
                continue
            if zones is not None and not any(
                l < x2 and r > x1 and top < y2 and end > y1 for x1, y1, x2, y2 in zones
            ):
                continue
            jobs[t["track_id"]].append((y, t["track_id"], box))
    result = []
    for group in jobs.values():
        if sample and len(group) > 5:
            indices = np.rint(
                np.array([0.05, 0.25, 0.5, 0.75, 0.95]) * (len(group) - 1)
            ).astype(int)
            group = [group[j] for j in indices]
        result.extend(group)
    return sorted(result)


@torch.inference_mode()
def predict(model, rgb, *, threshold=0.1, amp=False, pixel_threshold=0.5):
    """Return CPU arrays. Threshold zero keeps every query for diagnostics."""
    if not 0 <= threshold <= 1:
        raise ValueError(threshold)
    device = next(model.parameters()).device
    image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).to(device)
    with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
        out = model(image)
    scores = out["exists"].float().sigmoid()
    ids = torch.where(scores >= threshold)[0]
    masks = out["masks"][ids].float().sigmoid()
    weights = masks.flatten(1)
    weights = weights * (weights >= pixel_threshold)
    weights /= weights.sum(1, keepdim=True).clamp_min(1e-6)
    pixels = out["pixels"].flatten(1)
    mean = (weights.to(pixels.dtype) @ pixels.T).float()
    arrays = {
        "query_ids": ids,
        "existence": scores[ids],
        "masks": masks,
        "semantic": out["semantic"].float().sigmoid(),
        "embeddings": out["queries"][ids].float(),
        "mean": mean,
    }
    return {k: v.cpu().numpy() for k, v in arrays.items()}


def stream(model, image_id, im, jobs, **options):
    """bbox is half-open in source pixels. Add its left/top to local x/y."""
    for y, track_id, box in jobs:
        l, t, r, b = box
        if not (0 <= l < r <= im.width and 0 <= t < b <= im.height):
            raise ValueError((image_id, box, im.size))
        rgb = crop(im, t, b)[:, l:r]
        yield dict(
            image_id=image_id,
            track_id=track_id,
            y_start=y,
            bbox=box,
            rgb=rgb,
            **predict(model, rgb, **options),
        )
