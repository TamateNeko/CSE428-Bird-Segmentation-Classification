"""Run a model over a DataLoader and report all required metrics."""
from __future__ import annotations

import torch

from ..env import resolve_device
from .losses import JointLoss
from .metrics import ClassificationMetrics, SegmentationMetrics


def _to_device(device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    name = str(device).strip().lower()
    if name == "auto":
        return resolve_device("auto")
    try:
        return torch.device(device)
    except (RuntimeError, TypeError):
        return resolve_device(name)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    data_loader,
    device,
    num_classes: int = 200,
    loss_fn: torch.nn.Module | None = None,
) -> dict:
    """Evaluate ``model`` and return flat metrics + ``confusion_matrix``.

    Keys: ``mIoU, mean_Dice, top1_acc, top5_acc, macro_precision,
    macro_recall, macro_f1, confusion_matrix`` and, when batches exist,
    ``loss, seg_loss, cls_loss``.
    """
    device = _to_device(device)
    was_training = model.training
    model.to(device)
    model.eval()
    loss_fn = loss_fn or JointLoss()
    seg_metrics = SegmentationMetrics()
    cls_metrics = ClassificationMetrics(num_classes=num_classes)

    total_loss = total_seg = total_cls = 0.0
    n_batches = 0

    for batch in data_loader:
        images = batch["image"].to(device, non_blocking=(device.type == "cuda"))
        masks = batch["mask"].to(device, non_blocking=(device.type == "cuda"))
        labels = batch["label"].to(device, non_blocking=(device.type == "cuda"))

        seg_logits, class_logits = model(images)
        losses = loss_fn(seg_logits, masks, class_logits, labels)

        total_loss += float(losses["total"].item())
        total_seg += float(losses["seg"].item())
        total_cls += float(losses["cls"].item())
        n_batches += 1

        seg_metrics.update(seg_logits, masks)
        cls_metrics.update(class_logits, labels)

    metrics: dict = {}
    metrics.update(seg_metrics.compute())
    metrics.update(cls_metrics.compute())
    if n_batches:
        metrics["loss"] = total_loss / n_batches
        metrics["seg_loss"] = total_seg / n_batches
        metrics["cls_loss"] = total_cls / n_batches
    metrics["confusion_matrix"] = cls_metrics.get_confusion_matrix()
    metrics["num_samples"] = cls_metrics.count

    model.train(was_training)
    return metrics


__all__ = ["evaluate"]
