"""Demo inference: any image index → class prediction + segmentation overlay.

Examples::

    python -m birdseg.cli.infer --model unet --index 42
    python -m birdseg.cli.infer --model attention_unet --random 9
    python -m birdseg.cli.infer --checkpoint outputs/checkpoints/unet/best_model.pth --index 0 --split val

For every selected index a 3-panel figure is saved and the class names + IoU are printed in the
format required by the project guidelines.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless CLI saving; notebooks call plt.show themselves

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..config import load_config
from ..data.dataset import CUBDataset
from ..data.transforms import EvalTransforms
from ..engine.metrics import compute_iou_single
from ..engine.visualize import denormalize_image, plot_prediction_result
from ..env import autocast_settings, resolve_device
from ..models.attention_unet import AttentionUNetWithClassifier
from ..models.build import UNetWithClassifier

MODEL_ALIASES = {"base_unet": "unet", "unet": "unet", "attention_unet": "attention_unet"}


def _pretty(name: str) -> str:
    return str(name).replace("_", " ")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Demo inference for CSE428 bird segmentation/classification.")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--env", choices=["local", "colab", "kaggle"], default=None)
    p.add_argument("--model", choices=list(MODEL_ALIASES), default="unet",
                   help="checkpoint folder/model: unet (alias base_unet) or attention_unet")
    p.add_argument("--checkpoint", default=None, help="explicit checkpoint path (default: best_model.pth)")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--index", type=int, default=None, help="dataset index within the split")
    group.add_argument("--random", type=int, default=None, help="run on N random indices")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "xpu", "cuda", "cpu"], default=None)
    p.add_argument("--output-dir", default=None)
    return p


def _resolve_checkpoint(args, cfg) -> Path:
    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    model_key = MODEL_ALIASES[args.model]
    path = Path(cfg.paths.checkpoints_dir) / model_key / "best_model.pth"
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Train a model first with `python -m birdseg.cli.train` or pass --checkpoint PATH."
        )
    return path


def _build_model_from_checkpoint(checkpoint: dict, cfg, device: torch.device):
    info = checkpoint.get("model_info", {}) or {}
    backbone = str(info.get("backbone", cfg.model.backbone)).lower()
    features = info.get("features", cfg.model.features)
    kwargs = {
        "in_channels": int(info.get("in_channels", cfg.model.in_channels)),
        "out_channels": int(info.get("seg_out_channels", cfg.model.seg_out_channels)),
        "num_classes": int(info.get("num_classes", cfg.dataset.num_classes)),
        "features": features,
        "classifier_dropout": float(info.get("classifier_dropout", cfg.model.classifier_dropout)),
    }
    if backbone == "attention_unet":
        model = AttentionUNetWithClassifier(**kwargs)
    elif backbone == "unet":
        model = UNetWithClassifier(**kwargs)
    else:
        raise ValueError(f"Unsupported backbone in checkpoint: {backbone}")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def _predict_one(model, dataset, index, device, cfg, out_dir: Path, tag: str):
    sample = dataset[index]
    image_tensor = sample["image"].unsqueeze(0).to(device)
    use_amp, amp_dtype, _ = autocast_settings(device, bool(cfg.training.amp), cfg.training.amp_dtype)
    context = (
        torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)
        if use_amp else nullcontext()
    )
    with torch.no_grad(), context:
        seg_logits, class_logits = model(image_tensor)

    probs = torch.sigmoid(seg_logits.float())[0].squeeze(0).cpu().numpy()
    true_mask = sample["mask"].squeeze(0).cpu().numpy()
    true_label = int(sample["label"])
    pred_label = int(class_logits.argmax(dim=1).item())
    true_name = _pretty(dataset.classes.get(true_label, str(true_label)))
    pred_name = _pretty(dataset.classes.get(pred_label, str(pred_label)))
    iou = compute_iou_single(probs, true_mask)

    display_image = denormalize_image(
        sample["image"],
        mean=cfg.augmentation.normalize.mean,
        std=cfg.augmentation.normalize.std,
    )
    out_path = out_dir / f"{tag}_{dataset.split}_{index:05d}.png"
    fig = plot_prediction_result(
        image=display_image,
        true_mask=true_mask,
        pred_mask=probs,
        orig_class=true_name,
        pred_class=pred_name,
        iou=iou,
        save_path=out_path,
    )
    plt.close(fig)
    print(f"Sample index: {index} (image_id={sample['image_id']})")
    print(f'  Original class - "{true_name}"')
    print(f'  Predicted class - "{pred_name}"')
    print(f"  IoU - {iou * 100:.1f}%")
    print(f"  saved: {out_path}")
    return {
        "index": index,
        "image_id": int(sample["image_id"]),
        "true_class": true_name,
        "pred_class": pred_name,
        "iou": iou,
        "correct": true_label == pred_label,
        "path": str(out_path),
    }


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = load_config(args.config, env=args.env)
    if args.device is not None:
        cfg.device = args.device
    device = resolve_device(cfg.device, cfg.device_index)

    checkpoint_path = _resolve_checkpoint(args, cfg)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = _build_model_from_checkpoint(checkpoint, cfg, device)
    backbone = str((checkpoint.get("model_info") or {}).get("backbone", cfg.model.backbone))
    print(f"Loaded {backbone} from {checkpoint_path}")
    print(f"Device: {device}")

    dataset = CUBDataset(
        cfg.paths.data_root,
        split=args.split,
        image_size=tuple(cfg.dataset.image_size),
        mask_threshold=int(cfg.dataset.mask_threshold),
        transform=EvalTransforms(cfg.augmentation),
        val_split=float(cfg.dataset.val_split),
        split_seed=int(cfg.training.seed),
    )

    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg.paths.outputs_dir) / "exports" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = MODEL_ALIASES[args.model]

    if args.random is not None:
        if args.random < 1:
            raise ValueError("--random must be >= 1")
        n = min(args.random, len(dataset))
        rng = np.random.default_rng(args.seed)
        indices = [int(i) for i in rng.choice(len(dataset), size=n, replace=False)]
    else:
        indices = [args.index if args.index is not None else 0]

    results = []
    for index in indices:
        if index < 0:
            index += len(dataset)
        if not 0 <= index < len(dataset):
            raise IndexError(f"Index {index} out of range for split '{args.split}' (size {len(dataset)}).")
        results.append(_predict_one(model, dataset, index, device, cfg, out_dir, tag))

    if len(results) > 1:
        avg_iou = float(np.mean([r["iou"] for r in results]))
        acc = sum(r["correct"] for r in results) / len(results)
        print(f"\nSummary over {len(results)} samples: mean IoU {avg_iou * 100:.1f}% | accuracy {acc * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
