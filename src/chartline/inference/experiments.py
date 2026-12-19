"""Evaluate saved CPU checkpoints without modifying training runs."""

import csv
from pathlib import Path
from time import perf_counter

import torch
import yaml

from ..data.dataset import Samples
from ..data.reader import read_regions, rows
from ..data.sampling import windows
from ..evaluation.metrics import scores
from ..models.chartline import ChartLine
from ..training.checkpoint import directory
from ..utils.visualization import diagnostic
from .predictor import save_prediction


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def cases(path, ids):
    available = {}
    for row in rows(Path(path)):
        name = row["experiment_id"].strip()
        if (
            not name
            or name in available
            or Path(name).name != name
            or name in (".", "..")
        ):
            raise ValueError(f"Invalid or duplicate experiment ID: {name}")
        available[name] = row
    for name in ids:
        row = available[name]
        if not row["image_id"].strip() or not row["zone_id"].isdigit():
            raise ValueError(
                f"Fill image_id and zero-based zone_id for {name} in {path}"
            )
        if row["mode"] not in ("anchors", "full") or row["save_raw"] not in (
            "yes",
            "no",
        ):
            raise ValueError(f"Check mode and save_raw for {name}")
        yield name, row


@torch.inference_mode()
def run_experiments(c, path, ids, which="best"):
    selected = list(cases(path, ids))
    state = torch.load(
        directory(c) / f"{which}.pt", map_location="cpu", weights_only=True
    )
    trained = state["config"]
    model = ChartLine(trained)
    model.load_state_dict(state["model"])
    model.eval()
    train_keys = state["split"][0]
    for name, row in selected:
        key = (row["image_id"].strip(), int(row["zone_id"]))
        folder = Path(c["output_dir"]) / name
        if (folder / "metrics.csv").exists():
            print(name, "already saved. Use a new experiment ID to repeat.")
            continue
        if folder.exists():
            raise FileExistsError(
                f"Inspect incomplete or reserved folder {folder} before retrying"
            )
        # Include every training zone on this image, even if the zone IDs differ.
        same = [k for k in train_keys if k[0] == key[0]]
        reg = read_regions(c, {key[0]: {key[1], *(k[1] for k in same)}})
        seen = (
            windows(trained, reg, same) if trained["fixed_center"] is not None else []
        )
        if same and trained["fixed_center"] is None:
            # Conservatively treat the full training zones as potentially seen.
            seen = [(k, reg[k][0]) for k in same]
        full = row["mode"] == "full"
        if full:
            items = windows(c, reg, [key], inference=True)
        else:
            # Keep five anchors even for shorter zones. Deduplicate clipped starts.
            items = list(
                dict.fromkeys(
                    windows(dict(c, fixed_center=f), reg, [key])[0]
                    for f in c["anchors"]
                )
            )
        data = Samples(c, reg)
        _, top, _, bottom = reg[key][0]
        images = folder / "visualizations"
        images.mkdir(parents=True)
        raw = row["save_raw"] == "yes"
        if raw:
            (folder / "predictions").mkdir()
        info = dict(
            case=row,
            model_run=c["run"],
            model_update=state["progress"][0],
            checkpoint=which,
            settings=c,
        )
        (folder / "experiment.yaml").write_text(yaml.safe_dump(info), encoding="utf-8")
        with (folder / "metrics.tmp").open("w", newline="", encoding="utf-8") as f:
            for n, item in enumerate(items):
                _, box = item
                x, y, r, b = box
                image, g, *_ = data[item]
                start = perf_counter()
                o = model(image)
                elapsed = perf_counter() - start
                overlap = any(overlaps(box, t) for _, t in seen)
                record = dict(
                    experiment_id=name,
                    model_run=c["run"],
                    model_update=state["progress"][0],
                    image_id=key[0],
                    zone_id=key[1],
                    window_id=n,
                    relative_position=((y + b) / 2 - top) / (bottom - top),
                    x_start=x,
                    y_start=y,
                    x_end=r,
                    y_end=b,
                    training_overlap=int(overlap),
                    included=int(full or not overlap),
                    n_true=len(g),
                    n_pred=int((o["exists"].sigmoid() >= c["exist_threshold"]).sum()),
                    **scores(o, g, c),
                    inference_time=elapsed,
                )
                stem = f"window_{n:04d}"
                diagnostic(image, g, o, c, images / f"{stem}.png")
                if raw:
                    save_prediction(folder / "predictions" / f"{stem}.npz", box, o, c)
                if n == 0:
                    writer = csv.DictWriter(f, fieldnames=record)
                    writer.writeheader()
                writer.writerow(record)
                f.flush()
                print(
                    name,
                    n + 1,
                    "/",
                    len(items),
                    round(record["instance_score"], 4),
                    flush=True,
                )
                del o
        (folder / "metrics.tmp").rename(folder / "metrics.csv")
