"""Attention U-Net for bird segmentation.

Reference: Oktay et al., "Attention U-Net: Learning Where to Look for the
Pancreas", MIDL 2018. https://arxiv.org/abs/1804.03999

The encoder is identical to the Base U-Net. Each decoder skip connection is
first multiplied by a spatial attention map alpha in [0,1]:

    alpha = sigmoid(psi(ReLU(W_g(gate) + W_x(skip))))
    attended_skip = skip * alpha
    decoder_input = concat(upsampled, attended_skip)

The final output is raw segmentation logits (no sigmoid), like Base U-Net.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .heads import ClassifierHead
from .unet import DoubleConv, UNet, UpBlock


class AttentionGate(nn.Module):
    """Additive attention gate that filters an encoder skip feature map."""

    def __init__(
        self,
        gate_channels: int,
        skip_channels: int,
        inter_channels: int | None = None,
    ):
        super().__init__()
        inter = int(inter_channels or max(1, skip_channels // 2))
        self.W_g = nn.Sequential(
            nn.Conv2d(gate_channels, inter, kernel_size=1, bias=True),
            nn.BatchNorm2d(inter),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(skip_channels, inter, kernel_size=1, bias=True),
            nn.BatchNorm2d(inter),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Return ``skip * alpha`` with alpha shaped (B,1,H_skip,W_skip)."""
        g = self.W_g(gate)
        x = self.W_x(skip)
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=True)
        alpha = self.psi(self.relu(g + x))
        return skip * alpha


class AttentionUpBlock(nn.Module):
    """Upsample → attention-filtered skip → concatenate → DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        bilinear: bool = True,
    ):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            gate_channels = in_channels
            conv_in = in_channels + skip_channels
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            gate_channels = in_channels // 2
            conv_in = in_channels // 2 + skip_channels

        self.attention = AttentionGate(
            gate_channels=gate_channels,
            skip_channels=skip_channels,
            inter_channels=max(1, out_channels // 2),
        )
        self.conv = DoubleConv(conv_in, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = UpBlock._match_spatial(x, skip)
        attended_skip = self.attention(gate=x, skip=skip)
        return self.conv(torch.cat([attended_skip, x], dim=1))


class AttentionUNet(UNet):
    """Base U-Net encoder + attention-gated decoder (raw segmentation logits)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: Sequence[int] = (64, 128, 256, 512),
        bilinear: bool = True,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            bilinear=bilinear,
        )
        decoder = []
        in_ch = self.features[-1] * 2
        for i in range(len(self.features) - 1, -1, -1):
            out_ch = self.features[i]
            decoder.append(
                AttentionUpBlock(in_ch, self.features[i], out_ch, bilinear=bilinear)
            )
            in_ch = out_ch
        self.up_blocks = nn.ModuleList(decoder)


class AttentionUNetWithClassifier(nn.Module):
    """Attention U-Net + the same classifier head architecture, trained jointly."""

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
        self.attention_unet = AttentionUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            features=list(features),
            bilinear=bilinear,
        )
        self.classifier_head = ClassifierHead(
            in_features=int(features[-1]) * 2,
            num_classes=num_classes,
            dropout=classifier_dropout,
        )
        self.num_classes = int(num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(seg_logits, class_logits)`` — raw logits for both tasks."""
        seg_logits, bottleneck_features = self.attention_unet.forward_with_features(x)
        class_logits = self.classifier_head(bottleneck_features)
        return seg_logits, class_logits

    def forward_segmentation(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention_unet(x)


__all__ = [
    "AttentionGate",
    "AttentionUNet",
    "AttentionUNetWithClassifier",
    "AttentionUpBlock",
]
