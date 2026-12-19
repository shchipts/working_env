import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from .matcher import match


def segmentation(z, t, c):
    z, t = z.float().flatten(1), t.float().flatten(1)
    p = z.sigmoid()
    dice = 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)
    loss = bce(z, t, reduction="none")
    if c["focal_gamma"]:
        loss = loss * (p - t).abs().pow(c["focal_gamma"])
    return dice.mean(), loss.mean()


def losses(o, g, c):
    i, j = match(o, g, c)
    e = o["exists"].float()
    target = torch.zeros_like(e)
    target[i] = 1
    weights = torch.where(target.bool(), 1.0, c["empty_weight"])
    existence = (bce(e, target, reduction="none") * weights).sum() / weights.sum()
    semantic = sum(segmentation(o["semantic"][None], g.any(0)[None], c))
    instance = e.new_zeros(())
    if len(i):
        d, b = segmentation(o["masks"][i], g[j], c)
        instance = c["dice_weight"] * d + c["bce_weight"] * b
    return dict(instance=instance, semantic=semantic, existence=existence)
