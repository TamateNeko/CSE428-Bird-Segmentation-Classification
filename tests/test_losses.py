"""Step 7 tests: Dice, BCE+Dice and JointLoss."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from birdseg.engine.losses import BCEDiceLoss, DiceLoss, JointLoss


def test_dice_loss_perfect_and_known_half_mask():
    target = torch.ones((1, 1, 2, 2), dtype=torch.float32)
    loss_fn = DiceLoss(smooth=1.0)
    # perfect overlap -> 0
    assert loss_fn(target, target).item() == pytest.approx(0.0, abs=1e-6)

    half = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    # intersection=2, p_sum=2, t_sum=4 -> dice=(4+1)/(6+1)=5/7
    expected = 1.0 - 5.0 / 7.0
    assert loss_fn(half, target).item() == pytest.approx(expected, abs=1e-6)

    # both empty -> dice=1 -> loss 0
    zeros = torch.zeros_like(target)
    assert loss_fn(zeros, zeros).item() == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(ValueError):
        loss_fn(torch.ones((1, 1, 2, 2)), torch.ones((1, 1, 2, 3)))


def test_bce_dice_matches_manual_formula_and_is_differentiable():
    torch.manual_seed(0)
    seg_logits = torch.randn(2, 1, 4, 4, requires_grad=True)
    target = (torch.rand(2, 1, 4, 4) > 0.5).float()
    loss_fn = BCEDiceLoss()
    loss = loss_fn(seg_logits, target)

    manual = 0.5 * nn.BCEWithLogitsLoss()(seg_logits, target) + \
        0.5 * DiceLoss()(torch.sigmoid(seg_logits), target)
    assert torch.allclose(loss, manual, atol=1e-6)
    assert torch.isfinite(loss)
    loss.backward()
    assert seg_logits.grad is not None and torch.isfinite(seg_logits.grad).all()


def test_joint_loss_components_and_backward():
    torch.manual_seed(0)
    seg_logits = torch.randn(2, 1, 4, 4, requires_grad=True)
    class_logits = torch.randn(2, 5, requires_grad=True)
    true_mask = (torch.rand(2, 1, 4, 4) > 0.5).float()
    labels = torch.tensor([1, 3])

    loss_fn = JointLoss(seg_weight=1.0, cls_weight=0.5)
    out = loss_fn(seg_logits, true_mask, class_logits, labels)
    assert set(out) == {"total", "seg", "cls"}
    seg_expected = BCEDiceLoss()(seg_logits, true_mask)
    cls_expected = nn.CrossEntropyLoss()(class_logits, labels)
    assert torch.allclose(out["total"], seg_expected + 0.5 * cls_expected, atol=1e-6)
    assert out["seg"].item() == pytest.approx(float(seg_expected.detach()), abs=1e-6)
    assert out["cls"].item() == pytest.approx(float(cls_expected.detach()), abs=1e-6)
    assert out["total"].requires_grad
    assert not out["seg"].requires_grad and not out["cls"].requires_grad
    out["total"].backward()
    assert seg_logits.grad is not None and class_logits.grad is not None
    assert torch.isfinite(seg_logits.grad).all() and torch.isfinite(class_logits.grad).all()
