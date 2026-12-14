"""Paper-specific PyTorch architecture. No modifications to the core model registry."""

import torch
from torch import nn

from .probability import positive

CONFIGS = {1: dict(channels=64, kernel=9, lr=0.01), 2: dict(channels=512, kernel=10, lr=0.001)}
L2 = 1e-6
SLOPE = 0.3


def normalized(width: int) -> nn.BatchNorm1d:
    return nn.BatchNorm1d(width, eps=0.001, momentum=0.01)


class Block(nn.Module):
    def __init__(self, inputs: int, width: int, kernel: int):
        super().__init__()
        # SAME at stride 1 puts the extra zero on the right for an even kernel.
        self.path = nn.Sequential(
            nn.ConstantPad1d(((kernel - 1) // 2, kernel // 2), 0.0),
            nn.Conv1d(inputs, width, kernel),
            normalized(width),
            nn.LeakyReLU(SLOPE),
            nn.Conv1d(width, width, 1),
            normalized(width),
        )
        self.skip = nn.Identity() if inputs == width else nn.Sequential(nn.Conv1d(inputs, width, 1), normalized(width))
        self.activation = nn.LeakyReLU(SLOPE)

    def forward(self, x):
        return self.activation(self.path(x) + self.skip(x))


class ResNet(nn.Module):
    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.blocks = nn.Sequential(*(Block(i, channels, kernel) for i in (4, channels, channels)))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(17 * channels, 64), normalized(64), nn.LeakyReLU(SLOPE), nn.Linear(64, 1))
            for _ in range(2)
        )
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (4, 17):
            raise ValueError("Expected [batch,4,17]")
        hidden = self.blocks(x).transpose(1, 2).flatten(1)
        return positive(torch.cat([head(hidden) for head in self.heads], dim=1))

    def penalty(self):
        # Keras kernel L2 excludes biases, normalization and the two output kernels.
        kernels = [m.weight for m in self.blocks.modules() if isinstance(m, nn.Conv1d)]
        kernels.extend(head[0].weight for head in self.heads)
        return L2 * sum(w.square().sum() for w in kernels)
