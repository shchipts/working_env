import matplotlib.pyplot as plt
import numpy as np

from ..data.dataset import Samples
from ..data.reader import regions
from ..data.sampling import windows


def colors(masks):
    out = np.zeros((*masks.shape[1:], 3))
    for j, m in enumerate(masks):
        out[m.astype(bool)] += plt.cm.tab20(j % 20)[:3]
    return out.clip(0, 1)


def panel(entries):
    fig, axes = plt.subplots(
        1, len(entries), figsize=(4 * len(entries), 10), layout="constrained"
    )
    for ax, (name, data) in zip(axes, entries.items()):
        ax.imshow(data, cmap="gray", interpolation="nearest")
        ax.set_title(name)
        ax.axis("off")
    return fig


def inspect_window(c, index=0):
    reg = regions(c)
    data = Samples(c, reg)
    item = windows(c, reg, reg)[index]
    (i, z), box = item
    image, masks, ids, wraps = data[item]
    print(i, z, box, "curve indices", ids, "candidate wraps", wraps)
    entries = {
        "Scan": image.permute(1, 2, 0),
        "Instances": colors(masks.numpy()),
        "Union": masks.any(0),
    }
    try:
        entries["Reference PNG"] = np.asarray(data.scans.crop(i, box, True))
    except FileNotFoundError:
        print("No reference mask")
    return panel(entries)


def diagnostic(image, g, o, c, path):
    masks = (
        o["masks"][o["exists"].sigmoid() >= c["exist_threshold"]].sigmoid()
        >= c["pixel_threshold"]
    )
    a, b = masks.any(0).cpu().numpy(), g.any(0).cpu().numpy().astype(bool)
    fig = panel(
        {
            "Scan": image.permute(1, 2, 0),
            "Target": colors(g.cpu().numpy()),
            "Semantic": o["semantic"].sigmoid().cpu().numpy(),
            "Union": a,
            "Instances": colors(masks.cpu().numpy()),
            "FP red / FN blue": np.stack([a & ~b, a & b, b & ~a], -1).astype(float),
        }
    )
    fig.savefig(path)
    plt.close(fig)
