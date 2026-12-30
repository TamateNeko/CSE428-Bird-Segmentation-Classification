"""Training engine for joint segmentation + classification."""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR

from ..config import Config
from ..env import autocast_settings, resolve_device
from .evaluate import evaluate
from .losses import JointLoss
from .metrics import ClassificationMetrics, SegmentationMetrics


class Trainer:
    """Train one joint segmentation + classification model.

    Features: device-aware AMP (XPU bfloat16 / CUDA fp16+GradScaler / CPU off),
    gradient clipping, gradient accumulation, LR scheduler, early stopping,
    best + latest checkpoints, per-epoch history JSON, test evaluation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader,
        val_loader,
        config: Config,
        device,
        run_name: str | None = None,
        verbose: bool = True,
    ):
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.verbose = verbose

        if isinstance(device, torch.device):
            self.device = device
        else:
            name = str(device).strip().lower()
            if name in ("auto", "xpu", "cuda", "cpu"):
                self.device = resolve_device(name, int(getattr(config, "device_index", 0)))
            else:
                self.device = torch.device(device)

        self.model = model.to(self.device)
        self.num_classes = int(config.dataset.num_classes)

        run_name = run_name or config.output.run_name
        if not run_name or str(run_name).lower() == "default":
            run_name = config.model.backbone
        self.run_name = str(run_name)
        self.checkpoint_dir = Path(config.paths.checkpoints_dir) / self.run_name
        self.run_dir = Path(config.paths.outputs_dir) / "runs" / self.run_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        tcfg = config.training
        self.criterion = JointLoss(
            seg_weight=float(tcfg.seg_loss_weight),
            cls_weight=float(tcfg.cls_loss_weight),
        )
        self.grad_accum_steps = max(1, int(tcfg.grad_accum_steps))
        self.learning_rate = float(tcfg.learning_rate)
        self.weight_decay = float(tcfg.weight_decay)

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.use_amp, self.amp_dtype, self.use_scaler = autocast_settings(
            self.device, bool(tcfg.amp), str(tcfg.amp_dtype)
        )
        self.scaler = (
            torch.amp.GradScaler(self.device.type, enabled=True) if self.use_scaler else None
        )
        self.grad_clip_norm = 1.0

        self.next_epoch = 0
        self.best_val_loss = float("inf")
        self.best_epoch: int | None = None
        self.patience_counter = 0
        self.train_history: list[dict] = []
        self.val_history: list[dict] = []
        self.last_train_time_sec: float | None = None

    # ------------------------------------------------------------------ setup
    def _build_optimizer(self):
        name = str(self.config.training.optimizer).strip().lower()
        params = self.model.parameters()
        lr, wd = self.learning_rate, self.weight_decay
        if name == "adam":
            return Adam(params, lr=lr, weight_decay=wd)
        if name == "adamw":
            return AdamW(params, lr=lr, weight_decay=wd)
        if name == "sgd":
            return SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
        raise ValueError(f"Unknown optimizer '{self.config.training.optimizer}'. Use adam, adamw or sgd.")

    def _build_scheduler(self):
        name = str(self.config.training.scheduler).strip().lower()
        if name in ("none", "null", ""):
            return None
        num_epochs = max(1, int(self.config.training.num_epochs))
        if name == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=num_epochs)
        if name == "step":
            return StepLR(self.optimizer, step_size=10, gamma=0.5)
        if name == "plateau":
            return ReduceLROnPlateau(self.optimizer, mode="min", patience=5, factor=0.5)
        raise ValueError(f"Unknown scheduler '{self.config.training.scheduler}'.")

    def _autocast_context(self):
        if self.use_amp:
            return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=True)
        return nullcontext()

    def _to_device(self, batch):
        non_blocking = self.device.type == "cuda"
        images = batch["image"].to(self.device, non_blocking=non_blocking)
        masks = batch["mask"].to(self.device, non_blocking=non_blocking)
        labels = batch["label"].to(self.device, non_blocking=non_blocking)
        return images, masks, labels

    # ---------------------------------------------------------------- training
    def _step_optimizer(self) -> None:
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def train_epoch(self) -> dict[str, float]:
        """Train one epoch and return its loss + metric dictionary."""
        self.model.train()
        seg_metrics = SegmentationMetrics()
        cls_metrics = ClassificationMetrics(self.num_classes)
        total_loss = total_seg = total_cls = 0.0
        n_batches = 0
        len_loader = len(self.train_loader)
        if len_loader == 0:
            raise ValueError("train_loader is empty.")

        accum = self.grad_accum_steps
        self.optimizer.zero_grad(set_to_none=True)
        iterator = self.train_loader
        if self.verbose:
            from tqdm import tqdm
            iterator = tqdm(self.train_loader, desc=f"Epoch {self.next_epoch + 1} train", leave=False)

        for step, batch in enumerate(iterator, start=1):
            images, masks, labels = self._to_device(batch)
            with self._autocast_context():
                seg_logits, class_logits = self.model(images)
                losses = self.criterion(seg_logits, masks, class_logits, labels)

            # Correct scaling for the last, possibly shorter accumulation group.
            group_start = ((step - 1) // accum) * accum + 1
            group_end = min(group_start + accum - 1, len_loader)
            group_size = group_end - group_start + 1
            scaled_loss = losses["total"] / group_size
            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step % accum == 0 or step == len_loader:
                self._step_optimizer()

            total_loss += float(losses["total"].item())
            total_seg += float(losses["seg"].item())
            total_cls += float(losses["cls"].item())
            n_batches += 1
            seg_metrics.update(seg_logits.detach(), masks)
            cls_metrics.update(class_logits.detach(), labels)

            if self.verbose and hasattr(iterator, "set_postfix"):
                iterator.set_postfix({
                    "loss": f"{float(losses['total'].item()):.4f}",
                    "seg": f"{float(losses['seg'].item()):.4f}",
                    "cls": f"{float(losses['cls'].item()):.4f}",
                })

        return {
            "loss": total_loss / n_batches,
            "seg_loss": total_seg / n_batches,
            "cls_loss": total_cls / n_batches,
            **seg_metrics.compute(),
            **cls_metrics.compute(),
        }

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Run validation and return loss + all metrics."""
        self.model.eval()
        seg_metrics = SegmentationMetrics()
        cls_metrics = ClassificationMetrics(self.num_classes)
        total_loss = total_seg = total_cls = 0.0
        n_batches = 0

        iterator = self.val_loader
        if self.verbose:
            from tqdm import tqdm
            iterator = tqdm(self.val_loader, desc="Validating", leave=False)

        for batch in iterator:
            images, masks, labels = self._to_device(batch)
            with self._autocast_context():
                seg_logits, class_logits = self.model(images)
                losses = self.criterion(seg_logits, masks, class_logits, labels)

            total_loss += float(losses["total"].item())
            total_seg += float(losses["seg"].item())
            total_cls += float(losses["cls"].item())
            n_batches += 1
            seg_metrics.update(seg_logits, masks)
            cls_metrics.update(class_logits, labels)

        if n_batches == 0:
            raise ValueError("val_loader is empty.")
        return {
            "loss": total_loss / n_batches,
            "seg_loss": total_seg / n_batches,
            "cls_loss": total_cls / n_batches,
            **seg_metrics.compute(),
            **cls_metrics.compute(),
        }

    # -------------------------------------------------------------- persistence
    def save_checkpoint(self, filename: str) -> Path:
        path = self.checkpoint_dir / filename
        checkpoint = {
            "epoch": self.next_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "patience_counter": self.patience_counter,
            "train_history": self.train_history,
            "val_history": self.val_history,
            "model_info": {
                "backbone": self.config.model.backbone,
                "features": list(self.config.model.features),
                "num_classes": self.num_classes,
                "in_channels": int(self.config.model.in_channels),
                "seg_out_channels": int(self.config.model.seg_out_channels),
                "classifier_dropout": float(self.config.model.classifier_dropout),
                "run_name": self.run_name,
            },
        }
        torch.save(checkpoint, path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if checkpoint.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.next_epoch = int(checkpoint.get("epoch", 0))
        self.best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        self.best_epoch = checkpoint.get("best_epoch")
        self.patience_counter = int(checkpoint.get("patience_counter", 0))
        self.train_history = list(checkpoint.get("train_history", []))
        self.val_history = list(checkpoint.get("val_history", []))
        if self.verbose:
            print(f"Loaded checkpoint {path} (start epoch {self.next_epoch + 1})")

    def save_history(self) -> Path:
        path = self.run_dir / "history.json"
        payload = {
            "run_name": self.run_name,
            "backbone": self.config.model.backbone,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "train_time_sec": self.last_train_time_sec,
            "train": self.train_history,
            "val": self.val_history,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    # --------------------------------------------------------------- main loop
    def train(self) -> dict:
        """Run epochs starting from ``next_epoch``; restore best weights at the end."""
        num_epochs = int(self.config.training.num_epochs)
        patience = int(self.config.training.early_stopping_patience)
        train_start_time = time.perf_counter()

        if self.verbose:
            print("=" * 70)
            print(f"Training {self.run_name} on {self.device} | amp={self.use_amp} dtype={self.amp_dtype}")
            print(f"train samples: {len(self.train_loader.dataset) if hasattr(self.train_loader, 'dataset') else '?'} | "
                  f"train batches: {len(self.train_loader)}")
            print(f"epochs: {self.next_epoch + 1}..{num_epochs} | grad_accum={self.grad_accum_steps} | "
                  f"early_stop_patience={patience}")
            print("=" * 70)

        for epoch in range(self.next_epoch, num_epochs):
            t0 = time.perf_counter()
            train_metrics = self.train_epoch()
            val_metrics = self.validate()
            elapsed = time.perf_counter() - t0
            if self.device.type == "xpu" and hasattr(torch, "xpu"):
                torch.xpu.synchronize()

            lr_before_step = float(self.optimizer.param_groups[0]["lr"])
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            self.next_epoch = epoch + 1
            train_entry = {"epoch": epoch + 1, "lr": lr_before_step, **train_metrics}
            val_entry = {"epoch": epoch + 1, **val_metrics}
            self.train_history.append(train_entry)
            self.val_history.append(val_entry)

            improved = val_metrics["loss"] < self.best_val_loss
            if improved:
                self.best_val_loss = float(val_metrics["loss"])
                self.best_epoch = epoch + 1
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            self.save_checkpoint("latest_model.pth")
            if improved:
                self.save_checkpoint("best_model.pth")
            self.save_history()

            if self.verbose:
                print(
                    f"Epoch {epoch + 1}/{num_epochs} ({elapsed:.1f}s) | "
                    f"train_loss {train_metrics['loss']:.4f} | val_loss {val_metrics['loss']:.4f} | "
                    f"val_mIoU {val_metrics['mIoU']:.4f} | val_top1 {val_metrics['top1_acc']:.4f} | "
                    f"val_top5 {val_metrics['top5_acc']:.4f} | lr {lr_before_step:.2e}"
                )
                if improved:
                    print(f"  new best model saved (val_loss={self.best_val_loss:.4f})")

            if self.patience_counter >= patience:
                if self.verbose:
                    print(f"Early stopping at epoch {epoch + 1} (no improvement for {patience} epochs).")
                break

        best_path = self.checkpoint_dir / "best_model.pth"
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])

        train_time_sec = time.perf_counter() - train_start_time
        self.last_train_time_sec = train_time_sec
        self.save_history()
        if self.verbose:
            print(f"Total training time: {train_time_sec:.1f} s "
                  f"({train_time_sec / 60:.2f} min, {train_time_sec / 3600:.2f} h)")

        return {
            "train_history": self.train_history,
            "val_history": self.val_history,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "train_time_sec": train_time_sec,
            "best_checkpoint": str(best_path) if best_path.exists() else None,
            "run_dir": str(self.run_dir),
            "checkpoint_dir": str(self.checkpoint_dir),
        }

    def evaluate_test(self, test_loader) -> dict:
        """Final evaluation on the held-out test split."""
        return evaluate(
            self.model,
            test_loader,
            self.device,
            num_classes=self.num_classes,
            loss_fn=self.criterion,
        )


__all__ = ["Trainer"]
