"""Visualization helpers for EDA (and, in later steps, model results).

All helpers return the matplotlib ``Figure``; they save a PNG when
``save_path`` is given. Notebooks decide when to call ``plt.show()``.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch


def _to_rgb(image: Any) -> np.ndarray:
    """Convert a CHW tensor / HWC array image to float RGB in [0, 1]."""
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))
    else:
        arr = np.asarray(image)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected an RGB image (H, W, 3), got shape {arr.shape}.")
    if arr.size and float(arr.max()) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _to_mask(mask: Any) -> np.ndarray:
    """Convert a mask tensor/array to a 2-D float array."""
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().cpu().numpy()
    else:
        arr = np.asarray(mask)
    arr = np.squeeze(arr).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got shape {arr.shape}.")
    return arr


def mask_overlay(
    image: Any,
    mask: Any,
    alpha: float = 0.45,
    color: tuple[float, float, float] = (0.9, 0.1, 0.1),
) -> np.ndarray:
    """Blend a red semi-transparent overlay where ``mask > 0.5``."""
    rgb = _to_rgb(image)
    binary = _to_mask(mask) > 0.5
    out = rgb.copy()
    if binary.any():
        out[binary] = (1.0 - alpha) * out[binary] + alpha * np.asarray(color, dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def _save(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_mask_overlay_grid(
    samples: Sequence[dict],
    class_names: dict[int, str] | None = None,
    save_path: str | Path | None = None,
    title: str = "CUB-200-2011: images with binary mask overlays",
    nrows: int = 3,
    ncols: int = 3,
) -> plt.Figure:
    """Plot up to 9 samples in a 3×3 grid with red mask overlays.

    Each subplot is titled with the class name — the format requested in the
    project guidelines. ``samples`` items are dicts returned by ``CUBDataset``.
    """
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows))
    flat_axes = np.asarray(axes).reshape(-1)
    shown = min(len(samples), nrows * ncols)

    for idx in range(nrows * ncols):
        ax = flat_axes[idx]
        if idx >= shown:
            ax.axis("off")
            continue
        sample = samples[idx]
        overlay = mask_overlay(sample["image"], sample["mask"])
        ax.imshow(overlay)
        name = sample.get("class_name", f"Sample {idx}")
        if class_names is not None and "label" in sample:
            name = class_names.get(int(sample["label"]), name)
        ax.set_title(str(name).replace("_", " "), fontsize=10)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_class_distribution(
    distribution: Sequence[float] | Any,
    save_path: str | Path | None = None,
    title: str = "CUB-200-2011 — training images per class",
) -> plt.Figure:
    """Bar chart of the class distribution (pandas Series or sequence)."""
    values = np.asarray(
        distribution.values if hasattr(distribution, "values") else distribution,
        dtype=np.float64,
    ).reshape(-1)
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(np.arange(len(values)), values, color="#3b82f6", alpha=0.85)
    mean = float(values.mean()) if len(values) else 0.0
    ax.axhline(mean, color="#f97316", linestyle="--", linewidth=1.5, label=f"Mean = {mean:.1f}")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Class index")
    ax.set_ylabel("Number of images")
    ax.grid(axis="y", alpha=0.25)
    if len(values):
        ax.set_ylim(0, float(values.max()) * 1.15)
    if len(values) > 20:
        ticks = np.linspace(0, len(values) - 1, 11).astype(int)
        ax.set_xticks(ticks)
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_mask_threshold_example(
    image: Any,
    raw_mask: Any,
    threshold: int = 128,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Show original image, raw uint8 grayscale mask, and binary mask >= threshold."""
    raw = np.squeeze(np.asarray(raw_mask))
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2-D raw mask, got shape {raw.shape}.")
    binary = raw >= threshold
    levels = len(np.unique(raw))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(_to_rgb(image))
    axes[0].set_title("Original image", fontsize=12)
    axes[0].axis("off")

    im = axes[1].imshow(raw, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Raw grayscale mask ({levels} unique uint8 values)", fontsize=12)
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(binary, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Binary mask (raw mask >= {threshold})", fontsize=12)
    axes[2].axis("off")

    fig.suptitle(
        f"Mask certainty levels → binary mask at threshold {threshold}",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_mask_coverage_distribution(
    coverage: Sequence[float] | np.ndarray,
    save_path: str | Path | None = None,
    title: str = "CUB-200-2011 — bird mask coverage",
    bins: int = 40,
) -> plt.Figure:
    """Histogram of mask foreground fraction (bird pixels / all pixels)."""
    values = np.asarray(coverage, dtype=np.float64).reshape(-1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=bins, color="#3b82f6", alpha=0.8, edgecolor="white")
    mean = float(values.mean()) if len(values) else 0.0
    ax.axvline(mean, color="#f97316", linestyle="--", linewidth=1.5, label=f"Mean = {mean:.3f}")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Mask coverage (fraction of image)")
    ax.set_ylabel("Number of images")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def denormalize_image(
    image: Any,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Reverse ImageNet normalization to displayable RGB in [0, 1]."""
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))
    else:
        arr = np.asarray(image)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected an RGB image (H, W, 3), got shape {arr.shape}.")
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return np.clip(arr * std_arr + mean_arr, 0.0, 1.0)


def plot_prediction_result(
    image: Any,
    true_mask: Any,
    pred_mask: Any,
    orig_class: str,
    pred_class: str,
    iou: float,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Required 3-panel demo figure with class names and IoU header.

    Panels: ``Original image`` | ``Image + True mask overlay`` |
    ``Image + Predict mask overlay``. ``iou`` is a fraction in [0, 1].
    """
    rgb = _to_rgb(image)
    true = _to_mask(true_mask)
    pred = _to_mask(pred_mask)
    header = (
        f'Original class - "{orig_class}"\n'
        f'Predicted class - "{pred_class}"\n'
        f"IoU - {float(iou) * 100:.1f}%"
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    panels = [
        (rgb, "Original image"),
        (mask_overlay(rgb, true), "Image + True mask overlay"),
        (mask_overlay(rgb, pred), "Image + Predict mask overlay"),
    ]
    for ax, (panel, title) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle(header, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, save_path)
    return fig


def plot_training_curves(
    train_history: Sequence[dict],
    val_history: Sequence[dict],
    save_path: str | Path | None = None,
    model_name: str = "Model",
) -> plt.Figure:
    """Four training/validation curves: total loss, seg loss, cls loss, mIoU."""
    train_epochs = [h.get("epoch", i + 1) for i, h in enumerate(train_history)]
    val_epochs = [h.get("epoch", i + 1) for i, h in enumerate(val_history)]
    panels = [
        ("loss", "Total loss"),
        ("seg_loss", "Segmentation loss"),
        ("cls_loss", "Classification loss"),
        ("mIoU", "Validation mIoU"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot(train_epochs, [float(h.get(key, np.nan)) for h in train_history],
                "b-o", markersize=3, label="Train")
        ax.plot(val_epochs, [float(h.get(key, np.nan)) for h in val_history],
                "r-s", markersize=3, label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"{model_name} — training curves", fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_confusion_matrix_heatmap(
    confusion_matrix: Any,
    class_names: Sequence[str] | None = None,
    save_path: str | Path | None = None,
    title: str = "Confusion matrix",
    normalize: bool = True,
) -> plt.Figure:
    """Row-normalised seaborn heatmap of an ``(num_classes, num_classes)`` matrix."""
    import seaborn as sns

    cm = np.asarray(confusion_matrix)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Expected a square confusion matrix, got shape {cm.shape}.")
    if normalize:
        row_sums = cm.astype(np.float64).sum(axis=1, keepdims=True)
        matrix = np.divide(
            cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums > 0,
        )
        cbar_label = "Row-normalised count"
        vmax = 1.0
    else:
        matrix = cm
        cbar_label = "Count"
        vmax = None

    n = cm.shape[0]
    labels = list(class_names) if class_names is not None and len(class_names) == n else None
    show_labels = labels if (labels is not None and n <= 30) else False
    fig, ax = plt.subplots(figsize=(18, 16) if n > 30 else (9, 7))
    sns.heatmap(
        matrix, annot=(n <= 20), fmt=".2f" if normalize and n <= 20 else "d",
        cmap="Blues", vmin=0.0, vmax=vmax,
        xticklabels=show_labels, yticklabels=show_labels,
        cbar_kws={"label": cbar_label}, ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    if show_labels:
        ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


__all__ = [
    "denormalize_image",
    "mask_overlay",
    "plot_class_distribution",
    "plot_confusion_matrix_heatmap",
    "plot_mask_coverage_distribution",
    "plot_mask_overlay_grid",
    "plot_mask_threshold_example",
    "plot_prediction_result",
    "plot_training_curves",
]
