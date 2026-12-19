from collections import Counter

import torch

from ..training.losses import losses
from ..utils.visualization import diagnostic
from .metrics import scores


@torch.inference_mode()
def evaluate(model, data, items, c, plot=None):
    model.eval()
    totals = Counter()
    for n, item in enumerate(items):
        image, g, *_ = data[item]
        g = g.to(c["device"])
        o = model(image.to(c["device"]))
        totals.update(scores(o, g, c))
        totals["val_loss"] += float(sum(losses(o, g, c).values()))
        if n == 0 and plot:
            diagnostic(image, g, o, c, plot)
        del o
    return {k: v / len(items) for k, v in totals.items()}
