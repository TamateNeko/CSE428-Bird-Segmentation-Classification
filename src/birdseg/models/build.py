"""Joint segmentation + classification model and backbone factory."""
from __future__ import annotations

import torch
from torch import nn

from ..config import Config
from .heads import ClassifierHead
from .unet import UNet


class UNetWithClassifier(nn.Module):
    """Base U-Net + classifier head, trained jointly (raw logits for both tasks)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        num_classes: int = 200,
        features: tuple[int, ...] | list[int] = (64, 128, 256, 512),
        classifier_dropout: float = 0.5,
        bilinear: bool = True,
    ):
        super().__init__()
        self.unet = UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            features=list(features),
            bilinear=bilinear,
        )
        bottleneck_dim = int(features[-1]) * 2
        self.classifier_head = ClassifierHead(
            in_features=bottleneck_dim,
            num_classes=num_classes,
            dropout=classifier_dropout,
        )
        self.num_classes = int(num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(seg_logits, class_logits)`` — raw logits for both tasks."""
        seg_logits, bottleneck_features = self.unet.forward_with_features(x)
        class_logits = self.classifier_head(bottleneck_features)
        return seg_logits, class_logits

    def forward_segmentation(self, x: torch.Tensor) -> torch.Tensor:
        return self.unet(x)


def build_model(config: Config) -> nn.Module:
    """Create the joint model selected by ``config.model.backbone``."""
    backbone = str(config.model.backbone).strip().lower()
    features = [int(x) for x in config.model.features]
    num_classes = int(config.dataset.num_classes)
    dropout = float(config.model.classifier_dropout)
    in_channels = int(config.model.in_channels)
    out_channels = int(config.model.seg_out_channels)

    if backbone == "unet":
        return UNetWithClassifier(
            in_channels=in_channels,
            out_channels=out_channels,
            num_classes=num_classes,
            features=features,
            classifier_dropout=dropout,
        )

    if backbone == "attention_unet":
        try:
            from .attention_unet import AttentionUNetWithClassifier
        except ImportError as exc:  # Step 11 not built yet
            raise NotImplementedError(
                "attention_unet is implemented in Step 11 (src/birdseg/models/attention_unet.py)."
            ) from exc
        return AttentionUNetWithClassifier(
            in_channels=in_channels,
            out_channels=out_channels,
            num_classes=num_classes,
            features=features,
            classifier_dropout=dropout,
        )

    raise ValueError(
        f"Unknown model.backbone '{config.model.backbone}'. Supported: unet, attention_unet."
    )


__all__ = ["UNetWithClassifier", "build_model"]
