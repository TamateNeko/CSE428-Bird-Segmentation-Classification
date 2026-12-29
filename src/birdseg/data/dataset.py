"""PyTorch Dataset / DataLoaders for CUB-200-2011 bird segmentation + classification.

Each sample provides:

* ``image``  - float32 tensor ``(3, H, W)`` (0..1 before validation normalization)
* ``mask``   - float32 binary tensor ``(1, H, W)`` with values in {0, 1}
* ``label``  - int class index ``0..199``
* ``class_name``, paths, bounding box and image id for visualization / debugging

The binary mask is produced from the uint8 grayscale CUB segmentation by the
threshold from the project guidelines: ``pixel >= 128 -> 1``.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..config import Config
from ..env import PROJECT_ROOT
from .manifest import (
    DEFAULT_MANIFEST_PATH,
    ensure_split_manifest,
    load_cub_metadata,
)
from .transforms import get_transforms

Transform = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
VALID_SPLITS = ("train", "val", "test")


def _resolve_root(root: str | Path) -> Path:
    root_path = Path(root)
    if not root_path.is_dir() and not root_path.is_absolute():
        candidate = PROJECT_ROOT / root_path
        if candidate.is_dir():
            return candidate.resolve()
    return root_path


class RepeatedDataset(Dataset):
    """Repeat each base index ``factor`` times per epoch.

    With ``shuffle=True`` in the DataLoader and a stochastic train transform,
    every training image is seen ``factor`` times per epoch with a fresh random
    augmentation each time. Validation/test are never wrapped in this class.
    """

    def __init__(self, dataset: Dataset, factor: int = 1):
        factor = int(factor)
        if factor < 1:
            raise ValueError("RepeatedDataset factor must be >= 1.")
        self.dataset = dataset
        self.factor = factor

    def __len__(self) -> int:
        return len(self.dataset) * self.factor

    def __getitem__(self, idx: int) -> dict:
        length = len(self)
        if idx < 0:
            idx += length
        if not 0 <= idx < length:
            raise IndexError(f"index {idx} is out of range for {length} repeated samples")
        return self.dataset[idx % len(self.dataset)]

    def __getattr__(self, name: str):
        # Only called when normal attribute lookup fails; delegate to base dataset
        # (e.g. classes, df, get_class_distribution, get_random_samples).
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)


class CUBDataset(Dataset):
    """CUB-200-2011 dataset for joint bird segmentation and classification."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_size: tuple[int, int] = (256, 256),
        mask_threshold: int = 128,
        transform: Transform | None = None,
        manifest_path: str | Path | None = None,
        val_split: float = 0.15,
        split_seed: int = 42,
        validate_files: bool = True,
    ):
        if split not in VALID_SPLITS:
            raise ValueError(f"Unknown split '{split}'. Expected one of {VALID_SPLITS}.")
        self.root = _resolve_root(root)
        self.split = split
        self.image_size = (int(image_size[0]), int(image_size[1]))
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}.")
        self.mask_threshold = int(mask_threshold)
        if not 0 <= self.mask_threshold <= 255:
            raise ValueError("mask_threshold must be within 0..255.")
        self.transform = transform

        # Load/build/validate the shared split manifest (once for all models).
        self.manifest_path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
        manifest = ensure_split_manifest(
            self.root,
            manifest_path=self.manifest_path,
            val_split=val_split,
            seed=split_seed,
            validate_files=validate_files,
        )
        meta = load_cub_metadata(self.root, validate_files=False)

        split_lookup = manifest.set_index("image_id")["split"]
        meta = meta.copy()
        meta["split"] = meta["image_id"].map(split_lookup)
        if meta["split"].isna().any():
            raise ValueError("Split manifest is missing some image ids.")

        self.df = meta.loc[meta["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"The '{split}' split is empty.")

        self.classes: dict[int, str] = {
            int(row.class_id): str(row.class_name)
            for row in meta[["class_id", "class_name"]]
            .drop_duplicates()
            .sort_values("class_id")
            .itertuples(index=False)
        }
        self.num_classes = len(self.classes)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        rel_path = str(row["path"])
        mask_rel_path = str(Path(rel_path).with_suffix(".png"))

        image_path = self.root / "images" / rel_path
        mask_path = self.root / "segmentations" / mask_rel_path

        with Image.open(image_path) as im:
            image = im.convert("RGB")
        with Image.open(mask_path) as im:
            mask = im.convert("L")

        # PIL uses (width, height); our config uses (height, width).
        width, height = self.image_size[1], self.image_size[0]
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        # Nearest-neighbour keeps the mask edges sharp (no new intermediate values).
        mask = mask.resize((width, height), Image.Resampling.NEAREST)

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        mask_np = (np.asarray(mask) >= self.mask_threshold).astype(np.float32)

        # Optional transforms (from Step 4) receive the image and mask together,
        # so every spatial augmentation stays aligned.
        if self.transform is not None:
            out = self.transform(image_np, mask_np)
            if not isinstance(out, tuple) or len(out) != 2:
                raise TypeError(
                    "transform must return (image, mask); "
                    "the dataset then converts them to tensors."
                )
            image_np, mask_np = out

        image_np = np.asarray(image_np, dtype=np.float32)
        if image_np.ndim != 3 or image_np.shape[2] != 3:
            raise ValueError(f"Expected image (H, W, 3), got {image_np.shape}.")
        # Ground-truth mask must always stay binary.
        mask_np = (np.asarray(mask_np, dtype=np.float32) > 0.5).astype(np.float32)
        if mask_np.shape != self.image_size:
            raise ValueError(
                f"Mask shape {mask_np.shape} does not match image size {self.image_size}."
            )

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image_np.transpose(2, 0, 1))
        ).float()
        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(mask_np)
        ).unsqueeze(0).float()

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": int(row["class_id"]),
            "class_name": str(row["class_name"]),
            "image_id": int(row["image_id"]),
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "bbox": [
                float(row["bbox_x"]),
                float(row["bbox_y"]),
                float(row["bbox_w"]),
                float(row["bbox_h"]),
            ],
        }

    def get_class_distribution(self) -> pd.Series:
        """Number of images per class in this split (all classes included)."""
        counts = (
            self.df["class_id"]
            .value_counts()
            .reindex(list(self.classes.keys()), fill_value=0)
        )
        counts.index = [self.classes[int(i)] for i in counts.index]
        counts.name = "count"
        return counts

    def get_random_samples(self, n: int = 9, seed: int | None = None) -> list[dict]:
        """Return ``n`` random dataset items (same dict as ``__getitem__``)."""
        if not 1 <= n <= len(self):
            raise ValueError(f"n must be between 1 and {len(self)}, got {n}.")
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(self), size=n, replace=False)
        return [self[int(i)] for i in indices]


def get_dataloaders(
    config: Config,
    train_transform: Transform | None = None,
    val_transform: Transform | None = None,
    test_transform: Transform | None = None,
    manifest_path: str | Path | None = None,
    pin_memory: bool | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train / val / test DataLoaders from the typed config.

    If transforms are not supplied, they default to ``get_transforms(config, split)``:
    train gets stochastic synchronized image+mask augmentations, val/test get only
    ImageNet normalization. The train dataset is wrapped in ``RepeatedDataset``
    with ``config.augmentation.factor`` so each train image appears ``factor`` times
    per epoch (fresh random augmentation each time); val/test are untouched.
    ``pin_memory`` is only enabled for CUDA (not needed / not always available on
    XPU and CPU).
    """
    if train_transform is None:
        train_transform = get_transforms(config, "train")
    if val_transform is None:
        val_transform = get_transforms(config, "val")
    if test_transform is None:
        test_transform = get_transforms(config, "test")

    root = Path(config.paths.data_root)
    common = {
        "root": root,
        "image_size": tuple(config.dataset.image_size),
        "mask_threshold": int(config.dataset.mask_threshold),
        "manifest_path": manifest_path or DEFAULT_MANIFEST_PATH,
        "val_split": float(config.dataset.val_split),
        "split_seed": int(config.training.seed),
    }

    train_base = CUBDataset(split="train", transform=train_transform, **common)
    train_dataset = RepeatedDataset(train_base, factor=int(config.augmentation.factor))
    val_dataset = CUBDataset(split="val", transform=val_transform, **common)
    test_dataset = CUBDataset(split="test", transform=test_transform, **common)

    batch_size = int(config.training.batch_size)
    do_pin = (str(config.device).lower() == "cuda") if pin_memory is None else bool(pin_memory)

    generator = torch.Generator()
    generator.manual_seed(int(config.training.seed))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(config.training.num_workers),
        pin_memory=do_pin,
        drop_last=len(train_dataset) >= batch_size,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config.training.num_workers),
        pin_memory=do_pin,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config.training.num_workers),
        pin_memory=do_pin,
    )
    return train_loader, val_loader, test_loader
