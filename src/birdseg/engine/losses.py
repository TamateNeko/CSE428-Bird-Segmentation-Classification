"""Loss functions for joint bird segmentation and classification.

Segmentation models return **raw logits**, so BCE is computed with
``BCEWithLogitsLoss`` (numerically stable and autocast-safe on XPU/CUDA).
Dice is computed on ``sigmoid(logits)`` in float32.
"""
from __future__ import annotations

import torch
from torch import nn


class DiceLoss(nn.Module):
    """Soft Dice loss on per-sample binary masks (0 = perfect overlap)."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        if smooth < 0:
            raise ValueError("smooth must be >= 0.")
        self.smooth = float(smooth)

    def forward(self, probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """``probs`` are probabilities in [0, 1]; ``target`` is binary {0, 1}."""
        if probs.shape != target.shape:
            raise ValueError(
                f"DiceLoss expects equal shapes, got probs {tuple(probs.shape)} "
                f"and target {tuple(target.shape)}."
            )
        probs = probs.float()
        target = target.float()
        batch = probs.shape[0]
        p = probs.reshape(batch, -1)
        t = target.reshape(batch, -1)
        intersection = (p * t).sum(dim=1)
        denominator = p.sum(dim=1) + t.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """0.5 × BCEWithLogits(logits, target) + 0.5 × Dice(sigmoid(logits), target)."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        if bce_weight < 0 or dice_weight < 0:
            raise ValueError("BCEDiceLoss weights must be >= 0.")
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, seg_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if seg_logits.shape != target.shape:
            raise ValueError(
                f"BCEDiceLoss expects equal shapes, got logits {tuple(seg_logits.shape)} "
                f"and target {tuple(target.shape)}."
            )
        target = target.float()
        bce = self.bce(seg_logits, target)
        probs = torch.sigmoid(seg_logits.float())
        dice = self.dice(probs, target)
        return self.bce_weight * bce + self.dice_weight * dice


class JointLoss(nn.Module):
    """Total = seg_weight * BCEDice(seg_logits, mask) + cls_weight * CE(class_logits, label)."""

    def __init__(self, seg_weight: float = 1.0, cls_weight: float = 0.5):
        super().__init__()
        if seg_weight < 0 or cls_weight < 0:
            raise ValueError("JointLoss weights must be >= 0.")
        self.seg_weight = float(seg_weight)
        self.cls_weight = float(cls_weight)
        self.seg_loss = BCEDiceLoss()
        self.cls_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        seg_logits: torch.Tensor,
        true_mask: torch.Tensor,
        class_logits: torch.Tensor,
        true_labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return ``{'total','seg','cls'}``; ``total`` keeps the autograd graph."""
        seg = self.seg_loss(seg_logits, true_mask)
        cls = self.cls_loss(class_logits, true_labels.long())
        total = self.seg_weight * seg + self.cls_weight * cls
        return {"total": total, "seg": seg.detach(), "cls": cls.detach()}


__all__ = ["BCEDiceLoss", "DiceLoss", "JointLoss"]
