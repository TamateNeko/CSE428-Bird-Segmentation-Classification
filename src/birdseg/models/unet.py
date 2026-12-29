"""Base U-Net architecture for binary bird segmentation.

Reference: Ronneberger, Fischer & Brox, "U-Net: Convolutional Networks for
Biomedical Image Segmentation", MICCAI 2015. https://arxiv.org/abs/1505.04597

The network returns **raw segmentation logits** (no sigmoid). Use
``torch.sigmoid(logits)`` for probabilities, and train with
``BCEWithLogitsLoss`` (AMP-safe on XPU / CUDA).
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class DoubleConv(nn.Module):
    """Two consecutive (Conv2d 3×3 → BatchNorm2d → ReLU) blocks."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """MaxPool(2×2) → DoubleConv: halve spatial size, grow channels."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """Upsample → concatenate encoder skip → DoubleConv.

    bilinear=True  : nn.Upsample + conv on (in_channels + skip_channels)
    bilinear=False : ConvTranspose2d (halves channels) + conv on (in_channels//2 + skip_channels)
    The skip is resized/padded if odd input dimensions make the shapes differ.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        bilinear: bool = True,
    ):
        super().__init__()
        self.bilinear = bilinear
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            conv_in = in_channels + skip_channels
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            conv_in = in_channels // 2 + skip_channels
        self.conv = DoubleConv(conv_in, out_channels)

    @staticmethod
    def _match_spatial(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Center-crop or pad x so its H,W equal the skip's H,W."""
        target_h, target_w = skip.shape[-2:]
        h, w = x.shape[-2:]
        if h > target_h:
            top = (h - target_h) // 2
            x = x[..., top : top + target_h, :]
        elif h < target_h:
            pad_top = (target_h - h) // 2
            pad_bottom = target_h - h - pad_top
            x = F.pad(x, (0, 0, pad_top, pad_bottom))
        if w > target_w:
            left = (w - target_w) // 2
            x = x[..., :, left : left + target_w]
        elif w < target_w:
            pad_left = (target_w - w) // 2
            pad_right = target_w - w - pad_left
            x = F.pad(x, (pad_left, pad_right, 0, 0))
        return x

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self._match_spatial(x, skip)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Base U-Net for binary segmentation (raw logits).

    Default channels: encoder 64 → 128 → 256 → 512, bottleneck 1024,
    decoder 512 → 256 → 128 → 64, 1×1 conv to ``out_channels`` logits.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: Sequence[int] = (64, 128, 256, 512),
        bilinear: bool = True,
    ):
        super().__init__()
        features = [int(f) for f in features]
        if len(features) < 1:
            raise ValueError("features must contain at least one channel width.")
        if any(f <= 0 for f in features):
            raise ValueError(f"features must be positive, got {features}.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.features = features
        self.bilinear = bilinear

        # Encoder
        self.enc1 = DoubleConv(in_channels, features[0])
        self.down_blocks = nn.ModuleList(
            [DownBlock(features[i - 1], features[i]) for i in range(1, len(features))]
        )
        # Bottleneck: another pooling + double conv, channels double
        self.bottleneck = DownBlock(features[-1], features[-1] * 2)

        # Decoder (deepest first)
        decoder = []
        in_ch = features[-1] * 2
        for i in range(len(features) - 1, -1, -1):
            out_ch = features[i]
            decoder.append(UpBlock(in_ch, features[i], out_ch, bilinear=bilinear))
            in_ch = out_ch
        self.up_blocks = nn.ModuleList(decoder)

        # Segmentation head: 1×1 conv → raw logits (no sigmoid here)
        self.out_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run encoder + bottleneck; return (bottleneck features, skip list)."""
        skips: list[torch.Tensor] = []
        x = self.enc1(x)
        skips.append(x)                      # H, W, features[0]
        for down in self.down_blocks:
            x = down(x)
            skips.append(x)                  # H/2 ... H/8
        x = self.bottleneck(x)               # H/16, features[-1]*2
        return x, skips

    def decode(self, bottleneck: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        """Decoder + segmentation head from bottleneck and encoder skips."""
        x = bottleneck
        for up, skip in zip(self.up_blocks, reversed(skips)):
            x = up(x, skip)
        return self.out_conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw segmentation logits ``(B, out_channels, H, W)``."""
        bottleneck, skips = self.encode(x)
        return self.decode(bottleneck, skips)

    def get_encoder_features(self, x: torch.Tensor) -> torch.Tensor:
        """Bottleneck after global average pooling → ``(B, features[-1]*2)`` vector."""
        bottleneck, _ = self.encode(x)
        return F.adaptive_avg_pool2d(bottleneck, 1).flatten(1)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One encoder pass returning ``(seg_logits, pooled_bottleneck_features)``.

        The Step 6 joint model uses this to avoid running the encoder twice.
        """
        bottleneck, skips = self.encode(x)
        logits = self.decode(bottleneck, skips)
        pooled = F.adaptive_avg_pool2d(bottleneck, 1).flatten(1)
        return logits, pooled


__all__ = ["DoubleConv", "DownBlock", "UNet", "UpBlock"]
