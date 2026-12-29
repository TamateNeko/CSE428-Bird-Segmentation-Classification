"""Step 12–14 tests: inference helpers and Step 13 reporting outputs."""
from __future__ import annotations

import json

import numpy as np
import torch

from birdseg.cli import infer as infer_cli
from birdseg.config import Config
from birdseg.data.dataset import CUBDataset
from birdseg.data.manifest import build_split_manifest
from birdseg.data.transforms import EvalTransforms
from birdseg.engine.reporting import (
    build_comparison_table,
    comparison_table_markdown,
    generate_comparison_report,
    generate_run_report,
)
from birdseg.models.attention_unet import AttentionUNetWithClassifier
from birdseg.models.build import UNetWithClassifier

SMALL_FEATURES = [8, 16, 32, 64]


def _mini_config(mini_cub, tmp_path):
    manifest_path = tmp_path / "splits.csv"
    build_split_manifest(mini_cub, manifest_path, seed=42)
    cfg = Config()
    cfg.paths.data_root = mini_cub
    cfg.paths.outputs_dir = tmp_path / "outputs"
    cfg.paths.checkpoints_dir = tmp_path / "checkpoints"
    cfg.dataset.image_size = (32, 32)
    cfg.dataset.num_classes = 4
    cfg.model.features = SMALL_FEATURES
    cfg.model.classifier_dropout = 0.1
    cfg.training.batch_size = 4
    cfg.training.num_workers = 0
    cfg.training.seed = 42
    cfg.augmentation.factor = 1
    cfg.device = "cpu"
    return cfg, manifest_path


def test_predict_one_saves_result_and_returns_expected_fields(mini_cub, tmp_path):
    cfg, manifest_path = _mini_config(mini_cub, tmp_path)
    dataset = CUBDataset(
        mini_cub, split="val", image_size=(32, 32), mask_threshold=128,
        transform=EvalTransforms(cfg.augmentation), manifest_path=manifest_path,
    )
    model = UNetWithClassifier(
        in_channels=3, out_channels=1, num_classes=4,
        features=SMALL_FEATURES, classifier_dropout=0.1,
    ).eval()
    out_dir = tmp_path / "demo"
    out_dir.mkdir()
    result = infer_cli._predict_one(
        model, dataset, 0, torch.device("cpu"), cfg, out_dir, "unet"
    )
    assert set(result) == {
        "index", "image_id", "true_class", "pred_class", "iou", "correct", "path"
    }
    assert result["index"] == 0
    assert 0.0 <= result["iou"] <= 1.0
    assert result["path"].endswith(".png")
    assert (out_dir / "unet_val_00000.png").is_file()


def test_build_model_from_checkpoint_unet_and_attention(mini_cub, tmp_path):
    cfg, _ = _mini_config(mini_cub, tmp_path)
    for backbone, cls in (
        ("unet", UNetWithClassifier),
        ("attention_unet", AttentionUNetWithClassifier),
    ):
        model = cls(
            in_channels=3, out_channels=1, num_classes=4,
            features=SMALL_FEATURES, classifier_dropout=0.1,
        ).eval()
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "model_info": {
                "backbone": backbone,
                "features": SMALL_FEATURES,
                "num_classes": 4,
                "in_channels": 3,
                "seg_out_channels": 1,
                "classifier_dropout": 0.1,
            },
        }
        loaded = infer_cli._build_model_from_checkpoint(checkpoint, cfg, torch.device("cpu"))
        assert isinstance(loaded, cls) and not loaded.training
        with torch.no_grad():
            seg, cls_out = loaded(torch.randn(1, 3, 32, 32))
        assert seg.shape == (1, 1, 32, 32) and cls_out.shape == (1, 4)


def _write_fake_run(run_dir, name, offset=0.0):
    run_dir.mkdir(parents=True)
    train = [
        {"epoch": 1, "lr": 1e-3, "loss": 2.0 + offset, "seg_loss": 1.0, "cls_loss": 2.0, "mIoU": 0.2},
        {"epoch": 2, "lr": 5e-4, "loss": 1.5 + offset, "seg_loss": 0.8, "cls_loss": 1.4, "mIoU": 0.4},
    ]
    val = [
        {"epoch": 1, "loss": 2.1 + offset, "seg_loss": 1.1, "cls_loss": 2.1, "mIoU": 0.2,
         "top1_acc": 0.1, "top5_acc": 0.3, "macro_precision": 0.1, "macro_recall": 0.1, "macro_f1": 0.1},
        {"epoch": 2, "loss": 1.6 + offset, "seg_loss": 0.9, "cls_loss": 1.5, "mIoU": 0.35,
         "top1_acc": 0.2, "top5_acc": 0.4, "macro_precision": 0.2, "macro_recall": 0.2, "macro_f1": 0.2},
    ]
    (run_dir / "history.json").write_text(
        json.dumps({"run_name": name, "best_val_loss": 1.5, "best_epoch": 2, "train": train, "val": val}),
        encoding="utf-8",
    )
    metrics = {
        "mIoU": 0.5, "mean_Dice": 0.6, "top1_acc": 0.3, "top5_acc": 0.7,
        "macro_precision": 0.25, "macro_recall": 0.22, "macro_f1": 0.23,
        "loss": 1.5, "num_samples": 8,
    }
    (run_dir / "test_metrics.json").write_text(
        json.dumps({"run_name": name, "test_metrics": metrics}), encoding="utf-8"
    )
    np.save(run_dir / "confusion_matrix.npy", np.eye(4, dtype=np.int64) * 2)


def test_reporting_generates_figures_and_comparison_table(tmp_path):
    base_dir = tmp_path / "runs" / "unet"
    att_dir = tmp_path / "runs" / "attention_unet"
    _write_fake_run(base_dir, "unet")
    _write_fake_run(att_dir, "attention_unet", offset=0.05)

    report = generate_run_report(base_dir, out_dir=tmp_path / "reports" / "unet", model_name="Base U-Net")
    assert (tmp_path / "reports" / "unet" / "training_curves.png").is_file()
    assert (tmp_path / "reports" / "unet" / "confusion_matrix_heatmap.png").is_file()
    assert report["test_metrics"]["mIoU"] == 0.5

    table = build_comparison_table({"Base": {"mIoU": 0.5, "macro_f1": 0.2},
                                    "Attention": {"mIoU": 0.6, "macro_f1": 0.3}})
    assert list(table.columns) == ["Base", "Attention"]
    assert list(table.index)[:2] == ["mIoU", "Top-1 Acc"]
    md = comparison_table_markdown(table)
    assert "| Metric | Base | Attention |" in md
    assert "| mIoU |" in md

    comp = generate_comparison_report(
        {"Base": base_dir, "Attention": att_dir}, out_dir=tmp_path / "comparison"
    )
    assert (tmp_path / "comparison" / "comparison_table.csv").is_file()
    assert (tmp_path / "comparison" / "comparison_table.md").is_file()
    assert (tmp_path / "comparison" / "Base" / "training_curves.png").is_file()
    assert (tmp_path / "comparison" / "Attention" / "confusion_matrix_heatmap.png").is_file()
    assert comp["table"].shape == (6, 2)
