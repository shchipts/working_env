from collections import Counter

import torch

from ..training.losses import losses
from ..utils.visualization import diagnostic
from .metrics import scores


@torch.inference_mode()
def evaluate(model, data, items, c, plot=None, details=None):
    model.eval()
    totals = Counter()
    for n, item in enumerate(items):
        image, g, *_ = data[item]
        g = g.to(c["device"])
        o = model(image.to(c["device"]))
        metrics = scores(o, g, c)
        if c.get("sampling_mix"):
            delta = int((o["exists"].sigmoid() >= c["exist_threshold"]).sum()) - len(g)
            metrics.update(signed_count_error=delta, exact_count_accuracy=int(delta == 0))
        metrics["val_loss"] = float(sum(losses(o, g, c).values()))
        totals.update(metrics)
        if details is not None:
            details.append((item[0], metrics))
        if n == 0 and plot:
            diagnostic(image, g, o, c, plot)
        del o
    return {k: v / len(items) for k, v in totals.items()}
