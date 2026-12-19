"""Fixed-size epochs with capped expected window counts per training zone."""

import csv
import math
import random
from collections import Counter
from pathlib import Path

from .reader import rows
from .sampling import windows


class Mixture:
    def __init__(self, c, reg, keys, plan):
        self.c, self.reg, self.plan = c, reg, plan
        natural = self.natural = Counter(k for k, _ in windows(c, reg, keys))
        dense = {}
        for row in rows(Path(c["data_dir"]) / c["geometry"]):
            k = row["image_id"].strip(), int(row["zone_id"])
            if k not in natural:
                continue
            value = float(row["within_8px"])
            if k in dense or not 0 <= value <= 1:
                raise ValueError(f"Duplicate or invalid geometry for {k}")
            dense[k] = value >= c["dense_threshold"]
        if missing := natural.keys() - dense.keys():
            raise ValueError(f"Missing training geometry for {sorted(missing)}")
        styles = Counter()
        for k, n in natural.items():
            styles[plan[k][1]] += n
        total = sum(natural.values())
        dense_count = sum(n for k, n in natural.items() if dense[k])
        a, b, d = c["sampling_mix"]
        if not dense_count or min(a, b, d) <= 0 or not math.isclose(a + b + d, 1):
            raise ValueError("Check mixture weights and dense training coverage")
        norm = sum(map(math.sqrt, styles.values()))
        weights = {
            k: n
            * (
                a / total
                + b / (norm * math.sqrt(styles[plan[k][1]]))
                + d * dense[k] / dense_count
            )
            for k, n in natural.items()
        }
        # Redistribute excess proportionally among zones still below the cap.
        cap = c["oversampling_cap"]
        if cap < 1:
            raise ValueError("Oversampling cap must be at least one")
        self.target = {}
        while weights:
            scale = (total - sum(self.target.values())) / sum(weights.values())
            capped = [k for k, w in weights.items() if w * scale > cap * natural[k]]
            if not capped:
                self.target.update({k: w * scale for k, w in weights.items()})
                break
            for k in capped:
                self.target[k] = cap * natural[k]
                del weights[k]

    def epoch(self, epoch):
        # Systematic rounding preserves epoch size. Group visits for TIFF reuse.
        rng = random.Random(self.c["seed"] + epoch)
        keys = list(self.natural)
        rng.shuffle(keys)
        cursor = rng.random()
        items = []
        for k in keys:
            cursor += self.target[k]
            count = math.floor(cursor) - len(items)
            if count:
                repeats = math.ceil(count / self.natural[k])
                items.extend(
                    windows(self.c, self.reg, [k] * repeats, rng.randrange(2**32))[
                        :count
                    ]
                )
        return items

    def report(self, folder, seen):
        base, target = Counter(), Counter()
        for k, n in self.natural.items():
            style = self.plan[k][1]
            base[style] += n
            target[style] += self.target[k]
        with (folder / "sampling_by_style.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "visual_style",
                    "natural_per_epoch",
                    "expected_per_epoch",
                    "actual_windows",
                    "actual_share",
                ]
            )
            for s in sorted(base):
                writer.writerow(
                    [
                        s,
                        base[s],
                        target[s],
                        seen[s],
                        seen[s] / max(1, sum(seen.values())),
                    ]
                )
