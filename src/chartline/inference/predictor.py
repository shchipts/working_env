import numpy as np
import torch

from ..data.reader import Scans
from ..data.sampling import windows
from ..training.checkpoint import directory, load_model


@torch.inference_mode()
def predict_zone(c, image_id, zone_id, box, which="best"):
    model = load_model(c, which)
    scans = Scans(c)
    key = (image_id, zone_id)
    folder = directory(c) / "predictions" / f"{image_id}_{zone_id}_{which}"
    folder.mkdir(parents=True, exist_ok=True)
    for _, bbox in windows(c, {key: (box, None)}, [key], inference=True):
        image = torch.from_numpy(np.array(scans.crop(image_id, bbox))).permute(2, 0, 1)
        o = model(image.to(c["device"]))
        prob = o["masks"].sigmoid()
        weight = prob.flatten(1)
        weight = weight * (weight >= c["pixel_threshold"])
        weight /= weight.sum(1, keepdim=True).clamp_min(1e-6)
        pixels = o["pixels"].flatten(1)
        mean = weight @ pixels.T
        std = (weight @ pixels.square().T - mean.square()).clamp_min(0).sqrt()
        path = folder / f"row_{bbox[1]:07}.npz"
        np.savez_compressed(
            path,
            bbox=bbox,
            semantic=o["semantic"].sigmoid().half().cpu().numpy(),
            masks=prob.half().cpu().numpy(),
            existence=o["exists"].sigmoid().cpu().numpy(),
            embeddings=o["queries"].cpu().numpy(),
            mean=mean.cpu().numpy(),
            std=std.cpu().numpy(),
        )
        del o, prob, weight, pixels
        print(path)
    return folder
