import torch
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def match(o, g, c):
    # BCE(z,y) = softplus(z) - z*y. Avoid Q x N x H x W tensors.
    z = o["masks"].float().flatten(1)
    t = g.float().flatten(1)
    p = z.sigmoid()
    dice = 1 - (2 * p @ t.T + 1) / (p.sum(1, keepdim=True) + t.sum(1) + 1)
    bce = torch.nn.functional.softplus(z).mean(1, keepdim=True) - (z @ t.T) / z.shape[1]
    cost = (
        c["dice_weight"] * dice
        + c["bce_weight"] * bce
        - o["exists"].float().sigmoid()[:, None]
    )
    return linear_sum_assignment(cost.cpu().numpy())
