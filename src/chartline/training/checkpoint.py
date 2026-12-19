from pathlib import Path

import torch

from ..models.chartline import ChartLine


def directory(c):
    return Path(c["output_dir"]) / c["run"]


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_model(c, which="best"):
    state = torch.load(
        directory(c) / (which + ".pt"), map_location="cpu", weights_only=True
    )
    model = ChartLine(state["config"])
    model.load_state_dict(state["model"])
    return model.to(c["device"]).eval()
