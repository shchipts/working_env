"""CB-18 expected assigned F-score for deduplicated curves."""

import numpy as np
import pandas as pd

from .experiments import GRID, smooth
from .training import KEYS, probabilities, split_data


def quality_data(folder, ids):
    frame, fields = split_data(folder, ids)
    audit = pd.read_csv(folder / "audit.csv.gz", dtype={"image_id": str})
    scores = audit.loc[audit.status == "eligible", KEYS + ["assigned_f"]]
    if "assigned_f" in fields:
        raise ValueError("Target found in model inputs")
    frame = frame.merge(scores, how="left", on=KEYS, validate="one_to_one")
    y = frame.assigned_f
    if not (
        (frame.label.eq(0) & y.eq(0)) | (frame.label.eq(1) & y.between(0.5, 1))
    ).all():
        raise ValueError(f"Missing or inconsistent assigned_f in {folder}")
    return frame, fields


def predict_quality(model, candidates):
    if not candidates:
        return np.empty(0)
    frame = pd.DataFrame([c["features"] | {"branch": c["branch"]} for c in candidates])
    return np.clip(model.predict(frame[model.feature_names_]), 0, 1)


def validation_suite(model, baseline, grid=GRID):
    def predict(image_id, candidates):
        scores = predict_quality(model, candidates)
        return {
            "CB-13": smooth(candidates, probabilities(baseline, candidates)),
            "CB-18": scores,
            "CB-18+smooth": smooth(candidates, scores),
        }

    return {"CB-13": [0.40], "CB-18": grid, "CB-18+smooth": grid}, predict
