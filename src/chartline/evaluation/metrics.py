from scipy.optimize import linear_sum_assignment


def scores(o, g, c):
    keep = o["exists"].sigmoid() >= c["exist_threshold"]
    p = o["masks"][keep].sigmoid() >= c["pixel_threshold"]
    pred, true = p.any(0), g.any(0)

    def dice(a):
        return float((2 * (a & true).sum() + 1e-6) / (a.sum() + true.sum() + 1e-6))

    a, b = p.flatten(1).float(), g.flatten(1).float()
    sim = (2 * a @ b.T) / (a.sum(1, keepdim=True) + b.sum(1)).clamp_min(1)
    sim = sim.cpu().numpy()
    paired = sim[linear_sum_assignment(-sim)].sum()
    n = len(p) + len(g)
    hit = float((pred & true).sum())
    return dict(
        instance_score=float(2 * paired / n) if n else 1.0,
        count_error=abs(len(p) - len(g)),
        combined_dice=dice(pred),
        semantic_dice=dice(o["semantic"].sigmoid() >= c["pixel_threshold"]),
        precision=hit / max(1, int(pred.sum())),
        recall=hit / max(1, int(true.sum())),
    )
