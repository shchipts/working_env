import numpy as np
import torch

from .masks import rasterize
from .reader import Scans


class Samples:
    def __init__(self, c, regions):
        self.c, self.regions = c, regions
        self.scans = Scans(c)

    def __getitem__(self, item):
        key, box = item
        image = np.array(self.scans.crop(key[0], box))
        masks, ids, wraps = rasterize(self.c, self.regions[key], box)
        return (
            torch.from_numpy(image).permute(2, 0, 1),
            torch.from_numpy(masks),
            ids,
            wraps,
        )
