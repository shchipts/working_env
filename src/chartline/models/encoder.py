from torch import nn


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.skip = nn.Conv2d(a, b, 1)
        self.body = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1),
            nn.GroupNorm(4, b),
            nn.ReLU(),
            nn.Conv2d(b, b, 3, padding=1),
            nn.GroupNorm(4, b),
        )

    def forward(self, x):
        return (self.body(x) + self.skip(x)).relu()
