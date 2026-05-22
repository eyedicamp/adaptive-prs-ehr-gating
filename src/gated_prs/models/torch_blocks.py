from __future__ import annotations
from typing import List

import torch
import torch.nn as nn


def mlp(in_dim: int, hidden: List[int], dropout: float = 0.0, act: str = "relu") -> nn.Sequential:
    layers = []
    d = in_dim
    act_layer = nn.ReLU if act == "relu" else nn.GELU
    for h in (hidden or []):
        layers += [nn.Linear(d, h), act_layer(), nn.Dropout(dropout)]
        d = h
    return nn.Sequential(*layers)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], dropout: float = 0.0):
        super().__init__()
        self.backbone = mlp(in_dim, hidden, dropout=dropout)
        out_dim = hidden[-1] if hidden else in_dim
        self.out = nn.Linear(out_dim, 1)

    def forward(self, x):
        z = self.backbone(x)
        return self.out(z).squeeze(-1), z
