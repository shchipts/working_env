import torch
from torch import nn


class SequenceFusion(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.rows = nn.LSTM(c, c // 4, batch_first=True, bidirectional=True)
        self.cols = nn.LSTM(c, c // 4, batch_first=True, bidirectional=True)
        self.mix = nn.Sequential(nn.Linear(c, c), nn.GELU(), nn.Linear(c, c))

    def forward(self, x):
        # One variable-size window per forward pass.
        f = self.conv(x)[0].permute(1, 2, 0)
        rows = self.rows(f)[0]
        cols = self.cols(f.transpose(0, 1))[0].transpose(0, 1)
        return x + self.mix(torch.cat([rows, cols], -1)).permute(2, 0, 1)[None]
