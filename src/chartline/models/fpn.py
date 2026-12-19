from torch import nn
from torch.nn import functional as F

from .cma import ChannelAttention
from .encoder import Block
from .ssf import SequenceFusion


class Pyramid(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.up = nn.ModuleList()
        for i, b in enumerate(widths):
            a = widths[i - 1] if i else 3
            layers = [Block(a, b)]
            if i >= 2:
                layers.extend([SequenceFusion(b), ChannelAttention(b)])
            self.blocks.append(nn.Sequential(*layers))
            if i:
                self.up.append(nn.Conv2d(b, a, 1))

    def forward(self, x):
        levels = []
        for i, block in enumerate(self.blocks):
            x = block(F.max_pool2d(x, 2) if i else x)
            levels.append(x)
        for i in reversed(range(len(self.up))):
            levels[i] = levels[i] + F.interpolate(
                self.up[i](levels[i + 1]),
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            )
        return levels
