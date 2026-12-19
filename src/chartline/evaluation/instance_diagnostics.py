"""Offline evaluation of GPU-50 checkpoints at fixed validation windows."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from ..data.dataset import Samples
from ..data.reader import read_regions
from ..data.sampling import windows
from ..models.chartline import ChartLine
from ..utils.visualization import diagnostic, panel

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def _match(matrix):
    i, j = linear_sum_assignment(-matrix)
    return i, j, matrix[i, j]


def measure(out, target, ids, c, thresholds=THRESHOLDS):
    """Reuse the mask intersections across all existence cutoffs."""
    prob = out["exists"].sigmoid().cpu().numpy()
    masks = out["masks"].sigmoid() >= c["pixel_threshold"]
    a, b = masks.flatten(1).float(), target.flatten(1).float()
    area = a.sum(1)
    sim = ((2 * a @ b.T) / (area[:, None] + b.sum(1)).clamp_min(1)).cpu().numpy()
    pair = ((2 * a @ a.T) / (area[:, None] + area).clamp_min(1)).cpu().numpy()
    np.fill_diagonal(pair, 0)
    truth = target.bool().any(0)
    semantic = out["semantic"].sigmoid() >= c["pixel_threshold"]
    semantic_dice = float(
        (2 * (semantic & truth).sum() + 1e-6) / (semantic.sum() + truth.sum() + 1e-6)
    )
    n = len(ids)
    oi, oj, od = _match(sim)
    oracle = od.sum() / n if n else 1.0
    base = c["exist_threshold"]
    selected = np.flatnonzero(prob >= base)
    active = prob >= base
    qi, gi, _ = _match(sim[selected])
    matched = dict(zip(selected[qi], gi))
    best = dict(zip(oi, oj))
    queries = []
    for q, p in enumerate(prob):
        peers = selected[selected != q]
        partner = peers[pair[q, peers].argmax()] if len(peers) else None
        queries.append(
            {
                "query": q,
                "probability": float(p),
                "active": bool(active[q]),
                "area_px": int(area[q]),
                "matched": q in matched,
                "curve_id": ids[matched[q]] if q in matched else None,
                "matched_dice": sim[q, matched[q]] if q in matched else np.nan,
                "oracle_curve_id": ids[best[q]] if q in best else None,
                "max_peer_dice": pair[q, partner] if partner is not None else np.nan,
            }
        )
    pairs = [
        {"query_a": i, "query_b": j, "dice": pair[i, j]}
        for k, i in enumerate(selected)
        for j in selected[k + 1 :]
    ]
    results = []
    union = torch.zeros_like(truth)
    previous = np.zeros(len(prob), dtype=bool)
    for t in sorted(set(thresholds) | {base}, reverse=True):
        keep = prob >= t
        for q in np.flatnonzero(keep & ~previous):
            union |= masks[int(q)]
        previous = keep
        _, _, dice = _match(sim[keep])
        m = int(keep.sum())
        hit = int((union & truth).sum())
        size = int(union.sum())
        total = int(truth.sum())
        results.append(
            {
                "threshold": t,
                "n_true": n,
                "n_pred": m,
                "signed_error": m - n,
                "count_error": abs(m - n),
                "exact_count": float(m == n),
                "instance_score": 2 * float(dice.sum()) / (m + n) if m + n else 1.0,
                "matched_dice": dice.mean() if len(dice) else np.nan,
                "oracle_score": float(oracle),
                "combined_dice": (2 * hit + 1e-6) / (size + total + 1e-6),
                "semantic_dice": semantic_dice,
                "precision": hit / max(size, 1),
                "recall": hit / max(total, 1),
            }
        )
    return results, queries, pairs


class Diagnostics:
    def __init__(
        self, checkpoint, data_dir, annotations="train_curves.csv", device="cpu"
    ):
        self.path = Path(checkpoint)
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        self.c = c = dict(
            state["config"],
            device=device,
            data_dir=str(Path(data_dir).resolve()),
            annotations=annotations,
        )
        self.update = state["progress"][0]
        self.plan = state["selection_plan"]
        train, val = state["split"]
        self.train_images = {i for i, _ in train}
        selected = {}
        for i, z in val:
            selected.setdefault(i, set()).add(z)
        if not selected:
            raise ValueError("Checkpoint has no validation zones")
        print(f"{self.path.name}, update {self.update}, {len(val)} validation zones")
        reg = read_regions(c, selected)
        self.items = windows(c, reg, val)
        self.data = Samples(c, reg)
        self.model = ChartLine(c)
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()
        print(len(self.items), "validation windows", device)

    def _predict(self, index):
        image, target, ids, _ = self.data[self.items[index]]
        device = self.c["device"]
        out = self.model(image.to(device))
        return (
            image,
            target.to(device),
            ids,
            {k: out[k] for k in ("exists", "masks", "semantic")},
        )

    @torch.inference_mode()
    def run(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        scores, queries, pairs = [], [], []
        for index, (key, box) in enumerate(self.items):
            image, target, ids, out = self._predict(index)
            meta = {
                "window_id": index,
                "image_id": key[0],
                "zone_id": key[1],
                "visual_style": self.plan[key][1],
                "shared_image": key[0] in self.train_images,
                "y_start": box[1],
                "y_end": box[3],
            }
            for dest, records in zip(
                (scores, queries, pairs), measure(out, target, ids, self.c)
            ):
                dest.extend({**meta, **row} for row in records)
            del out, target, image
            if (index + 1) % 10 == 0 or index + 1 == len(self.items):
                print(f"{index + 1}/{len(self.items)} windows", flush=True)
        sweep = pd.DataFrame(scores)
        fields = list(sweep.columns)[list(sweep.columns).index("n_true") :]
        base = sweep[sweep.threshold == self.c["exist_threshold"]].copy()
        base["oracle_gap"] = base.oracle_score - base.instance_score
        q = pd.DataFrame(queries)
        p = pd.DataFrame(pairs, columns=[*meta, "query_a", "query_b", "dice"])

        def summary(by):
            grouped = base.groupby(by)
            return (
                grouped[[f for f in fields if f != by] + ["oracle_gap"]]
                .mean()
                .assign(windows=grouped.size())
                .reset_index()
            )

        tables = {
            "windows": base,
            "thresholds": sweep.groupby("threshold")[fields].mean().reset_index(),
            "by_style": summary("visual_style"),
            "by_count": summary("n_true"),
            "by_shared_image": summary("shared_image"),
            "queries": q,
            "query_summary": q.groupby("query")
            .agg(
                mean_probability=("probability", "mean"),
                activation_rate=("active", "mean"),
                match_rate=("matched", "mean"),
                mean_matched_dice=("matched_dice", "mean"),
                mean_area_px=("area_px", "mean"),
                mean_peer_dice=("max_peer_dice", "mean"),
            )
            .reset_index(),
            "pairs": p,
            "threshold_windows": sweep,
        }
        for name, table in tables.items():
            table.to_csv(output / f"{name}.csv", index=False, float_format="%.8g")
        return tables

    @torch.inference_mode()
    def inspect(self, index, output, query_ids=None, threshold=None):
        """Recompute one window so the validation pass need not store logits."""
        image, target, ids, out = self._predict(index)
        c = self.c.copy()
        if threshold is not None:
            c["exist_threshold"] = threshold
        path = Path(output) / f"window_{index}_t{c['exist_threshold']}.png"
        diagnostic(image, target, out, c, path)
        prob = out["exists"].sigmoid().cpu().numpy()
        if query_ids is None:
            query_ids = np.argsort(-prob)[:5]
        maps = {"Scan": image.permute(1, 2, 0)}
        for q in query_ids:
            maps[f"Q{q}  p={prob[q]:.3f}"] = out["masks"][q].sigmoid().cpu().numpy()
        print(self.items[index], "original curve indices", ids)
        return path, panel(maps)
