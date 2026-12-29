"""Step 12–13 tests: result visualization functions."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from birdseg.engine.visualize import (
    denormalize_image,
    plot_confusion_matrix_heatmap,
    plot_prediction_result,
    plot_training_curves,
)


def test_denormalize_image_numpy_and_tensor():
    mean = [0.1, 0.2, 0.3]
    std = [0.2, 0.3, 0.4]
    zeros = np.zeros((4, 4, 3), dtype=np.float32)
    out = denormalize_image(zeros, mean, std)
    assert out.shape == (4, 4, 3)
    assert np.allclose(out, np.broadcast_to(np.asarray(mean, dtype=np.float32), out.shape))

    tensor = torch.zeros(3, 4, 4)
    out2 = denormalize_image(tensor, mean, std)
    assert out2.shape == (4, 4, 3)
    assert np.allclose(out2, out)
    with pytest.raises(ValueError):
        denormalize_image(np.zeros((4, 4)))


def test_plot_prediction_result_has_required_panels_and_header(tmp_path):
    rng = np.random.default_rng(0)
    image = rng.random((32, 32, 3), dtype=np.float32)
    true = np.zeros((32, 32), dtype=np.float32)
    true[8:24, 8:24] = 1.0
    pred = np.zeros((32, 32), dtype=np.float32)
    pred[10:22, 10:22] = 1.0
    path = tmp_path / "prediction.png"
    fig = plot_prediction_result(
        image, true, pred, "Black_footed_Albatross", "Laysan_Albatross", 0.6,
        save_path=path,
    )
    assert len(fig.axes) == 3
    assert [ax.get_title() for ax in fig.axes] == [
        "Original image",
        "Image + True mask overlay",
        "Image + Predict mask overlay",
    ]
    header = fig._suptitle.get_text()
    assert 'Original class - "Black_footed_Albatross"' in header
    assert 'Predicted class - "Laysan_Albatross"' in header
    assert "IoU - 60.0%" in header
    assert path.is_file() and path.stat().st_size > 0
    plt.close(fig)


def test_plot_training_curves_has_four_subplots(tmp_path):
    train = [
        {"epoch": 1, "loss": 2.0, "seg_loss": 1.0, "cls_loss": 2.0, "mIoU": 0.2},
        {"epoch": 2, "loss": 1.5, "seg_loss": 0.8, "cls_loss": 1.4, "mIoU": 0.4},
    ]
    val = [
        {"epoch": 1, "loss": 2.1, "seg_loss": 1.1, "cls_loss": 2.1, "mIoU": 0.2},
        {"epoch": 2, "loss": 1.6, "seg_loss": 0.9, "cls_loss": 1.5, "mIoU": 0.35},
    ]
    path = tmp_path / "curves.png"
    fig = plot_training_curves(train, val, save_path=path, model_name="Base U-Net")
    assert len(fig.axes) == 4
    assert all(len(ax.lines) == 2 for ax in fig.axes)
    assert path.is_file() and path.stat().st_size > 0
    plt.close(fig)


def test_plot_confusion_matrix_heatmap_normalized(tmp_path):
    cm = np.array([[3, 1], [0, 2]], dtype=np.int64)
    path = tmp_path / "cm.png"
    fig = plot_confusion_matrix_heatmap(
        cm, class_names=["A", "B"], save_path=path,
        title="Test confusion matrix", normalize=True,
    )
    assert path.is_file() and path.stat().st_size > 0
    assert "Test confusion matrix" in fig.axes[0].get_title()
    plt.close(fig)

    fig2 = plot_confusion_matrix_heatmap(cm, normalize=False)
    plt.close(fig2)
    with pytest.raises(ValueError):
        plot_confusion_matrix_heatmap(np.zeros((2, 3)))
