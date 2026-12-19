import torch
from torch import nn


def positions(x):
    _, d, h, w = x.shape
    freq = 2 * torch.pi * torch.arange(1, d // 4 + 1, device=x.device)
    y, z = torch.meshgrid(
        torch.linspace(0, 1, h, device=x.device),
        torch.linspace(0, 1, w, device=x.device),
        indexing="ij",
    )
    angles = torch.stack([y, z], -1)[..., None] * freq
    return torch.cat([angles.sin(), angles.cos()], -1).reshape(1, h * w, d).to(x.dtype)


class Queries(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["query_dim"]
        self.initial = nn.Embedding(c["queries"], d)
        self.proj = nn.ModuleList(
            nn.Conv2d(a, d, 1) for a in c["encoder_channels"][-2:]
        )
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(d, 4, 4 * d, dropout=0, batch_first=True)
            for _ in range(3)
        )
        self.exists = nn.Linear(d, 1)
        self.mask = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.Linear(d, c["mask_dim"])
        )

    def forward(self, levels):
        q = self.initial.weight[None]
        memory = []
        for proj, f in zip(self.proj, levels[-2:]):
            x = proj(f)
            memory.append(x.flatten(2).transpose(1, 2) + positions(x))
        for layer, index in zip(self.layers, [1, 0, 1]):
            q = layer(q, memory[index])
        q = q[0]
        return q, self.exists(q).squeeze(-1), self.mask(q)
