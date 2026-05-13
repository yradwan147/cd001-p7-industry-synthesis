"""Three model architectures for CIFAR-10 benchmarked in cd001-p4.

* MLP — flatten + 3 fully-connected layers (the "baseline that
  obviously underfits image data" reference).
* SmallCNN — three Conv blocks + a small classifier head, trainable
  in under 15 min on a single Apple Silicon MPS GPU.
* SmallCNNDropout — same SmallCNN with dropout on the classifier
  head, used for the over-fitting ablation.

All three accept (B, 3, 32, 32) input and produce (B, 10) logits.
Project 7's industry synthesis re-uses SmallCNN as a feature
extractor.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Strawman: a pure-feedforward classifier over flattened pixels."""

    def __init__(self, n_classes: int = 10, hidden: int = 512) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(3 * 32 * 32, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class SmallCNN(nn.Module):
    """3-block conv encoder + small classifier head. ~250K params."""

    def __init__(self, n_classes: int = 10, dropout: float = 0.0) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 16 -> 8
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # global pool -> (B, 128, 1, 1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """128-dim feature embedding, used by Project 7."""
        return self.features(x).flatten(start_dim=1)


def build(name: str, **kw) -> nn.Module:
    name = name.lower()
    if name == "mlp":
        return MLP(**kw)
    if name == "cnn":
        return SmallCNN(**kw)
    if name == "cnn_dropout":
        return SmallCNN(dropout=0.3, **kw)
    raise ValueError(f"unknown model name {name!r}")
