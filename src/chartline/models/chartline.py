import torch
from torch import nn
from torch.nn import functional as F

from .fpn import Pyramid
from .instance_decoder import Queries


class ChartLine(nn.Module):
    """Single RGB uint8 window in CHW order. Return unpadded logits."""

    def __init__(self, c):
        super().__init__()
        self.multiple = c["pad_multiple"]
        self.pyramid = Pyramid(c["encoder_channels"])
        self.queries = Queries(c)
        d = c["mask_dim"]
        self.pixel = nn.Sequential(
            nn.Conv2d(c["encoder_channels"][0], d, 3, padding=1),
            nn.GroupNorm(4, d),
            nn.ReLU(),
        )
        self.semantic = nn.Conv2d(d, 1, 1)

    def forward(self, image):
        _, h, w = image.shape
        m = self.multiple
        x = F.pad(image[None].float() / 127.5 - 1, (0, -w % m, 0, -h % m), value=1)
        levels = self.pyramid(x)
        q, e, masks = self.queries(levels)
        pixels = self.pixel(levels[0])[:, :, :h, :w]
        return dict(
            semantic=self.semantic(pixels)[0, 0],
            masks=torch.einsum("qd,dhw->qhw", masks, pixels[0]),
            exists=e,
            queries=q,
            pixels=pixels[0],
        )
