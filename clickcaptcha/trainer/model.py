"""Small embedding CNN and triplet loss for glyph matching."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Embedder(nn.Module):
    """32x32 grayscale glyph -> L2-normalised embedding."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 4
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(128, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x).flatten(1)
        return F.normalize(self.projection(features), dim=1)


def triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: float = 0.3,
) -> torch.Tensor:
    """Cosine-distance triplet loss (embeddings are already normalised)."""
    distance_positive = 1.0 - (anchor * positive).sum(dim=1)
    distance_negative = 1.0 - (anchor * negative).sum(dim=1)
    return F.relu(distance_positive - distance_negative + margin).mean()
