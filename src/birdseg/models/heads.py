"""Classification head attached to the U-Net encoder bottleneck."""
from __future__ import annotations

import torch
from torch import nn


class ClassifierHead(nn.Module):
    """MLP classifier: 1024 → 512 → 256 → num_classes raw logits.

    No softmax here — ``nn.CrossEntropyLoss`` expects raw logits.
    BatchNorm1d requires batch size > 1 while training (the train DataLoader
    uses ``drop_last`` to avoid a size-1 final batch).
    """

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


__all__ = ["ClassifierHead"]
