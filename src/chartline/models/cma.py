from torch import nn
from torch.nn.functional import normalize


class ChannelAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.qkv = nn.Conv2d(c, c * 3, 1)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, x):
        q, k, v = self.qkv(x).reshape(1, 3, 4, x.shape[1] // 4, -1).unbind(1)
        attention = (
            normalize(q, dim=-1) @ normalize(k, dim=-1).transpose(-1, -2)
        ).softmax(-1)
        return x + self.out((attention @ v).reshape_as(x))
