"""Segmentation and classification metrics for CSE428.

* Segmentation: mean IoU (foreground / bird) and mean Dice per image.
* Classification: top-1, top-5, macro precision/recall/F1 and 200×200 confusion matrix.

Inputs are raw model logits (the metrics apply sigmoid / softmax themselves).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


class SegmentationMetrics:
    """Accumulate per-image foreground IoU and Dice over batches."""

    def __init__(self, threshold: float = 0.5):
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        self.threshold = float(threshold)
        self.reset()

    def reset(self) -> None:
        self._iou_sum = 0.0
        self._dice_sum = 0.0
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    @torch.no_grad()
    def update(
        self,
        seg_logits: torch.Tensor,
        target: torch.Tensor,
        from_logits: bool = True,
    ) -> None:
        """Add a batch. ``seg_logits`` / ``target`` shape: (B,1,H,W) or (B,H,W)."""
        if seg_logits.shape != target.shape:
            raise ValueError(
                f"SegmentationMetrics shape mismatch: pred {tuple(seg_logits.shape)} "
                f"vs target {tuple(target.shape)}."
            )
        pred = seg_logits.detach().float()
        probs = torch.sigmoid(pred) if from_logits else pred
        pred_bin = (probs > self.threshold).float()
        tgt = target.detach().float()
        batch = pred_bin.shape[0]
        p = pred_bin.reshape(batch, -1)
        t = tgt.reshape(batch, -1)
        self._count += int(batch)
        if batch == 0:
            return

        intersection = (p * t).sum(dim=1)
        p_sum = p.sum(dim=1)
        t_sum = t.sum(dim=1)
        union = p_sum + t_sum - intersection
        # Both empty -> 1.0 (perfect agreement); otherwise IoU = inter / union.
        iou = torch.where(
            union > 0,
            intersection / union.clamp_min(1e-7),
            torch.ones_like(union),
        )
        dice = (2.0 * intersection + 1e-7) / (p_sum + t_sum + 1e-7)
        self._iou_sum += float(iou.sum().item())
        self._dice_sum += float(dice.sum().item())

    def compute(self) -> dict[str, float]:
        if self._count == 0:
            return {"mIoU": 0.0, "mean_Dice": 0.0}
        return {
            "mIoU": self._iou_sum / self._count,
            "mean_Dice": self._dice_sum / self._count,
        }


class ClassificationMetrics:
    """Accumulate top-1/top-5 accuracy, macro P/R/F1 and confusion matrix."""

    def __init__(self, num_classes: int = 200, top_k: int = 5):
        if int(num_classes) < 1:
            raise ValueError("num_classes must be >= 1.")
        self.num_classes = int(num_classes)
        self.top_k = int(top_k)
        self.reset()

    def reset(self) -> None:
        self._probs: list[np.ndarray] = []
        self._preds: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    @torch.no_grad()
    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        if logits.ndim != 2 or logits.shape[1] != self.num_classes:
            raise ValueError(
                f"Expected logits (B,{self.num_classes}), got {tuple(logits.shape)}."
            )
        probs = torch.softmax(logits.detach().float(), dim=1).cpu().numpy()
        preds = probs.argmax(axis=1).astype(np.int64)
        y = labels.detach().cpu().numpy().astype(np.int64).reshape(-1)
        if len(y) != len(preds):
            raise ValueError("Batch size of labels and logits differ.")
        if len(y) and (y.min() < 0 or y.max() >= self.num_classes):
            raise ValueError("Labels contain a class index out of range.")
        self._probs.append(probs)
        self._preds.append(preds)
        self._labels.append(y)
        self._count += len(y)

    def _arrays(self):
        if self._count == 0:
            return None, None, None
        return (
            np.concatenate(self._labels),
            np.concatenate(self._preds),
            np.concatenate(self._probs, axis=0),
        )

    def compute(self) -> dict[str, float]:
        y_true, y_pred, y_prob = self._arrays()
        if y_true is None:
            return {
                "top1_acc": 0.0,
                "top5_acc": 0.0,
                "macro_precision": 0.0,
                "macro_recall": 0.0,
                "macro_f1": 0.0,
            }
        top1 = float((y_pred == y_true).mean())
        k = min(self.top_k, self.num_classes)
        topk_idx = np.argsort(-y_prob, axis=1)[:, :k]
        top5 = float(np.any(topk_idx == y_true[:, None], axis=1).mean())
        labels = list(range(self.num_classes))
        macro_p = float(precision_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ))
        macro_r = float(recall_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ))
        macro_f1 = float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ))
        return {
            "top1_acc": top1,
            "top5_acc": top5,
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": macro_f1,
        }

    def get_confusion_matrix(self) -> np.ndarray:
        """(num_classes, num_classes) counts: rows=true, cols=predicted."""
        y_true, y_pred, _ = self._arrays()
        if y_true is None:
            return np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        return confusion_matrix(
            y_true, y_pred, labels=list(range(self.num_classes))
        ).astype(np.int64)


def compute_iou_single(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """IoU for a single probability/logit mask (sigmoid applied if needed)."""
    pred = np.asarray(pred_mask, dtype=np.float32)
    true = np.asarray(true_mask, dtype=np.float32)
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {true.shape}.")
    # If values look like logits (outside [0,1]), apply sigmoid first.
    if pred.size and (pred.min() < -1e-6 or pred.max() > 1.0 + 1e-6):
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -60, 60)))
    p = (pred > threshold).astype(np.float32)
    t = (true > 0.5).astype(np.float32)
    intersection = float((p * t).sum())
    union = float(p.sum() + t.sum() - intersection)
    if union == 0.0:
        return 1.0
    return intersection / union


__all__ = ["ClassificationMetrics", "SegmentationMetrics", "compute_iou_single"]
