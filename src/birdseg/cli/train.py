"""Train a joint segmentation + classification model from the command line.

Examples::

    python -m birdseg.cli.train --config configs/base.yaml --env local
    python -m birdseg.cli.train --config configs/base.yaml --env colab --num-epochs 30
    python -m birdseg.cli.train --env local --num-epochs 1 --max-train-batches 2 \
        --max-val-batches 1 --max-test-batches 1 --run-name smoke
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import load_config
from ..data.dataset import get_dataloaders
from ..engine.train import Trainer
from ..env import resolve_device, seed_everything
from ..models.build import build_model


class _LimitedLoader:
    """Wrap a DataLoader to use only the first N batches (smoke tests)."""

    def __init__(self, loader, limit: int):
        self.loader = loader
        self.limit = max(1, int(limit))

    def __len__(self) -> int:
        return min(len(self.loader), self.limit)

    def __iter__(self):
        for idx, batch in enumerate(self.loader):
            if idx >= self.limit:
                break
            yield batch

    def __getattr__(self, name):
        if name == "loader":
            raise AttributeError(name)
        return getattr(self.loader, name)


def _limit(loader, limit: int | None):
    return loader if limit is None else _LimitedLoader(loader, limit)


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return ivalue


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the CSE428 bird U-Net + classifier jointly.")
    p.add_argument("--config", default="configs/base.yaml", help="path to base.yaml")
    p.add_argument("--env", choices=["local", "colab", "kaggle"], default=None,
                   help="environment config (default: auto-detect)")
    p.add_argument("--run-name", "--run_name", dest="run_name", default=None,
                   help="name for checkpoints/runs (default: model backbone)")
    p.add_argument("--backbone", choices=["unet", "attention_unet"], default=None,
                   help="override config.model.backbone")
    p.add_argument("--num-epochs", "--num_epochs", dest="num_epochs", type=_positive_int, default=None)
    p.add_argument("--batch-size", "--batch_size", dest="batch_size", type=_positive_int, default=None)
    p.add_argument("--learning-rate", "--learning_rate", "--lr", dest="learning_rate", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", choices=["auto", "xpu", "cuda", "cpu"], default=None)
    p.add_argument("--device-index", "--device_index", dest="device_index", type=int, default=None)
    p.add_argument("--resume", default=None, help="checkpoint path, or 'auto' for latest_model.pth")
    p.add_argument("--max-train-batches", "--max_train_batches", dest="max_train_batches",
                   type=_positive_int, default=None, help="smoke only: limit train batches per epoch")
    p.add_argument("--max-val-batches", "--max_val_batches", dest="max_val_batches",
                   type=_positive_int, default=None, help="smoke only: limit validation batches")
    p.add_argument("--max-test-batches", "--max_test_batches", dest="max_test_batches",
                   type=_positive_int, default=None, help="smoke only: limit test batches")
    p.add_argument("--quiet", action="store_true", help="less console output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict = {}
    if args.num_epochs is not None:
        overrides["training.num_epochs"] = args.num_epochs
    if args.batch_size is not None:
        overrides["training.batch_size"] = args.batch_size
    if args.learning_rate is not None:
        overrides["training.learning_rate"] = args.learning_rate
    if args.seed is not None:
        overrides["training.seed"] = args.seed
    if args.backbone is not None:
        overrides["model.backbone"] = args.backbone

    cfg = load_config(args.config, env=args.env, overrides=overrides or None)
    if args.device is not None:
        cfg.device = args.device
    if args.device_index is not None:
        cfg.device_index = args.device_index

    seed_everything(cfg.training.seed)
    device = resolve_device(cfg.device, cfg.device_index)
    verbose = not args.quiet
    if verbose:
        print(f"Environment: {cfg.environment} | device: {device} | seed: {cfg.training.seed}")

    model = build_model(cfg)
    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Model: {cfg.model.backbone} | parameters: {n_params:,}")

    train_loader, val_loader, test_loader = get_dataloaders(cfg)
    train_loader = _limit(train_loader, args.max_train_batches)
    val_loader = _limit(val_loader, args.max_val_batches)
    test_loader = _limit(test_loader, args.max_test_batches)

    trainer = Trainer(
        model, train_loader, val_loader, cfg, device,
        run_name=args.run_name, verbose=verbose,
    )
    if args.resume:
        resume_path = (
            trainer.checkpoint_dir / "latest_model.pth"
            if args.resume.lower() == "auto"
            else Path(args.resume)
        )
        if not resume_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        trainer.load_checkpoint(resume_path)

    train_start = time.perf_counter()
    try:
        results = trainer.train()
    finally:
        train_wall_sec = time.perf_counter() - train_start
        if verbose:
            print(f"Total training wall time: {train_wall_sec:.1f} s "
                  f"({train_wall_sec / 60:.2f} min, {train_wall_sec / 3600:.2f} h)")
    eval_start = time.perf_counter()
    test_metrics = trainer.evaluate_test(test_loader)
    eval_wall_sec = time.perf_counter() - eval_start
    if verbose:
        print(f"Test evaluation time: {eval_wall_sec:.1f} s ({eval_wall_sec / 60:.2f} min)")

    run_dir = Path(trainer.run_dir)
    scalar_metrics = {
        key: float(value)
        for key, value in test_metrics.items()
        if key != "confusion_matrix"
    }
    metrics_payload = {
        "run_name": trainer.run_name,
        "model": cfg.model.backbone,
        "environment": cfg.environment,
        "device": str(device),
        "best_val_loss": results["best_val_loss"],
        "best_epoch": results["best_epoch"],
        "training_time_sec": float(train_wall_sec),
        "evaluation_time_sec": float(eval_wall_sec),
        "test_metrics": scalar_metrics,
    }
    (run_dir / "test_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    np.save(run_dir / "confusion_matrix.npy", test_metrics["confusion_matrix"])
    (run_dir / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8"
    )

    if verbose:
        print("\n=== Test metrics ===")
        for key in (
            "mIoU", "mean_Dice", "top1_acc", "top5_acc",
            "macro_precision", "macro_recall", "macro_f1", "loss",
        ):
            if key in scalar_metrics:
                print(f"  {key}: {scalar_metrics[key]:.4f}")
        print(f"Saved history: {run_dir / 'history.json'}")
        print(f"Saved test metrics: {run_dir / 'test_metrics.json'}")
        print(f"Best checkpoint: {results['best_checkpoint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
