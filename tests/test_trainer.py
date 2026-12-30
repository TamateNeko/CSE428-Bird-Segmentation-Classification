"""Steps 8–10 tests: Trainer loop, resume, checkpoints, evaluation consistency."""
from __future__ import annotations

import copy
import json

import pytest
import torch

from birdseg.config import Config
from birdseg.data.dataset import get_dataloaders
from birdseg.data.manifest import build_split_manifest
from birdseg.engine.evaluate import evaluate
from birdseg.engine.train import Trainer
from birdseg.env import seed_everything
from birdseg.models.build import UNetWithClassifier

SMALL_FEATURES = [8, 16, 32, 64]


def _small_config(mini_cub, tmp_path, num_epochs: int = 1) -> tuple[Config, object]:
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
    cfg.training.num_epochs = num_epochs
    cfg.training.grad_accum_steps = 2
    cfg.training.scheduler = "cosine"
    cfg.training.amp = True
    cfg.training.early_stopping_patience = 10
    cfg.augmentation.factor = 1
    cfg.device = "cpu"
    return cfg, manifest_path


def test_trainer_train_resume_evaluate_and_checkpoints(mini_cub, tmp_path):
    seed_everything(42)
    cfg, manifest_path = _small_config(mini_cub, tmp_path, num_epochs=1)
    train_loader, val_loader, test_loader = get_dataloaders(
        cfg, manifest_path=manifest_path, pin_memory=False
    )
    model = UNetWithClassifier(
        in_channels=3, out_channels=1, num_classes=4,
        features=SMALL_FEATURES, classifier_dropout=0.1,
    )
    trainer = Trainer(
        model, train_loader, val_loader, cfg, torch.device("cpu"),
        run_name="unit_run", verbose=False,
    )
    assert trainer.use_amp is False
    assert trainer.scaler is None
    assert trainer.grad_accum_steps == 2
    assert trainer.next_epoch == 0
    assert trainer.best_val_loss == float("inf")

    results = trainer.train()
    assert trainer.next_epoch == 1
    assert len(trainer.train_history) == 1 and len(trainer.val_history) == 1
    assert results["best_epoch"] == 1
    assert results["best_val_loss"] > 0 and torch.isfinite(torch.tensor(results["best_val_loss"]))
    assert results["train_time_sec"] > 0
    for key in ("loss", "seg_loss", "cls_loss", "mIoU", "mean_Dice", "top1_acc",
                "top5_acc", "macro_precision", "macro_recall", "macro_f1"):
        assert key in trainer.train_history[0]
        assert key in trainer.val_history[0]
        assert torch.isfinite(torch.tensor(float(trainer.val_history[0][key])))

    best_path = trainer.checkpoint_dir / "best_model.pth"
    latest_path = trainer.checkpoint_dir / "latest_model.pth"
    history_path = trainer.run_dir / "history.json"
    assert best_path.is_file() and latest_path.is_file() and history_path.is_file()
    history_json = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(history_json["train"]) == 1 and len(history_json["val"]) == 1

    # Resume into a fresh model/trainer for epoch 2
    cfg2 = copy.deepcopy(cfg)
    cfg2.training.num_epochs = 2
    model2 = UNetWithClassifier(
        in_channels=3, out_channels=1, num_classes=4,
        features=SMALL_FEATURES, classifier_dropout=0.1,
    )
    trainer2 = Trainer(
        model2, train_loader, val_loader, cfg2, torch.device("cpu"),
        run_name="unit_run", verbose=False,
    )
    trainer2.load_checkpoint(latest_path)
    assert trainer2.next_epoch == 1
    assert len(trainer2.val_history) == 1
    results2 = trainer2.train()
    assert trainer2.next_epoch == 2
    assert len(trainer2.train_history) == 2 and len(trainer2.val_history) == 2
    assert results2["best_val_loss"] <= results["best_val_loss"] + 1e-12

    # Final evaluation on held-out test split
    test_metrics = trainer2.evaluate_test(test_loader)
    assert test_metrics["confusion_matrix"].shape == (4, 4)
    assert test_metrics["num_samples"] == 8
    for key in ("mIoU", "mean_Dice", "top1_acc", "top5_acc",
                "macro_precision", "macro_recall", "macro_f1", "loss"):
        assert torch.isfinite(torch.tensor(float(test_metrics[key])))

    standalone = evaluate(
        trainer2.model, test_loader, torch.device("cpu"),
        num_classes=4, loss_fn=trainer2.criterion,
    )
    for key in ("mIoU", "mean_Dice", "top1_acc", "top5_acc",
                "macro_precision", "macro_recall", "macro_f1", "loss"):
        assert standalone[key] == pytest.approx(test_metrics[key], abs=1e-6)
    assert standalone["confusion_matrix"].shape == (4, 4)

    # After train(), weights equal the best checkpoint.
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    for name, tensor in trainer2.model.state_dict().items():
        assert torch.equal(tensor.cpu(), best["model_state_dict"][name].cpu())


def test_trainer_rejects_empty_val_loader(mini_cub, tmp_path):
    cfg, manifest_path = _small_config(mini_cub, tmp_path, num_epochs=1)
    train_loader, _, _ = get_dataloaders(cfg, manifest_path=manifest_path, pin_memory=False)
    model = UNetWithClassifier(3, 1, 4, SMALL_FEATURES, 0.1)
    trainer = Trainer(
        model, train_loader, [], cfg, torch.device("cpu"),
        run_name="empty_val", verbose=False,
    )
    with pytest.raises(ValueError, match="val_loader is empty"):
        trainer.validate()
