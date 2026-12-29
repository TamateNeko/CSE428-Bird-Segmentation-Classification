"""Step 9 tests: IoU/Dice segmentation metrics and classification metrics."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from birdseg.engine.metrics import (
    ClassificationMetrics,
    SegmentationMetrics,
    compute_iou_single,
)


def test_segmentation_metrics_perfect_empty_and_half_mask():
    target = torch.tensor(
        [[[[1.0, 1.0], [0.0, 0.0]]], [[[1.0, 0.0], [1.0, 0.0]]]]
    )
    m = SegmentationMetrics()
    m.update(target, target, from_logits=False)  # perfect probabilities
    assert m.count == 2
    out = m.compute()
    assert out["mIoU"] == pytest.approx(1.0, abs=1e-6)
    assert out["mean_Dice"] == pytest.approx(1.0, abs=1e-6)

    # Both empty -> IoU = 1, Dice = 1
    m.reset()
    zeros = torch.zeros((1, 1, 2, 2))
    m.update(zeros, zeros, from_logits=False)
    assert m.compute()["mIoU"] == pytest.approx(1.0)
    assert m.compute()["mean_Dice"] == pytest.approx(1.0)

    # Half of an all-ones target predicted: IoU=0.5, Dice=2/3
    m.reset()
    ones = torch.ones((1, 1, 2, 2))
    half = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    m.update(half, ones, from_logits=False)
    out = m.compute()
    assert out["mIoU"] == pytest.approx(0.5, abs=1e-6)
    assert out["mean_Dice"] == pytest.approx(2.0 / 3.0, abs=1e-5)


def test_segmentation_metrics_apply_sigmoid_to_logits():
    # logits: +10 -> sigmoid ~1, -10 -> ~0 => perfect match to target
    logits = torch.tensor([[[[10.0, 10.0], [-10.0, -10.0]]]])
    target = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    m = SegmentationMetrics()
    m.update(logits, target)  # from_logits=True default
    assert m.compute()["mIoU"] > 0.999
    with pytest.raises(ValueError):
        m.update(logits, torch.ones((1, 1, 3, 3)))


def test_classification_metrics_perfect_all_classes():
    n = 6
    labels = torch.arange(n)
    logits = torch.eye(n) * 10.0
    m = ClassificationMetrics(num_classes=n)
    m.update(logits, labels)
    out = m.compute()
    assert out["top1_acc"] == pytest.approx(1.0)
    assert out["top5_acc"] == pytest.approx(1.0)
    for key in ("macro_precision", "macro_recall", "macro_f1"):
        assert out[key] == pytest.approx(1.0)
    cm = m.get_confusion_matrix()
    assert cm.shape == (n, n)
    assert np.array_equal(cm, np.eye(n, dtype=np.int64))


def test_classification_metrics_top5_and_confusion_shifted():
    n = 10
    labels = torch.arange(n)
    logits = torch.zeros(n, n)
    for i in range(n):
        logits[i, (i + 1) % n] = 5.0  # top-1 prediction is wrong
        logits[i, i] = 4.0            # true class is ranked 2nd -> top-5 hit
    m = ClassificationMetrics(num_classes=n)
    m.update(logits, labels)
    out = m.compute()
    assert out["top1_acc"] == pytest.approx(0.0)
    assert out["top5_acc"] == pytest.approx(1.0)
    assert out["macro_precision"] == pytest.approx(0.0)
    assert out["macro_recall"] == pytest.approx(0.0)
    assert out["macro_f1"] == pytest.approx(0.0)
    cm = m.get_confusion_matrix()
    expected = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        expected[i, (i + 1) % n] = 1
    assert np.array_equal(cm, expected)


def test_compute_iou_single():
    target = np.array([[1, 1], [0, 0]], dtype=np.float32)
    probs = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    assert compute_iou_single(probs, target) == pytest.approx(1.0)
    half = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    assert compute_iou_single(half, target) == pytest.approx(0.5)
    assert compute_iou_single(np.zeros_like(target), np.zeros_like(target)) == 1.0
    # large logits are detected as logits and converted with sigmoid
    logits = np.array([[10.0, 10.0], [-10.0, -10.0]], dtype=np.float32)
    assert compute_iou_single(logits, target) > 0.999
