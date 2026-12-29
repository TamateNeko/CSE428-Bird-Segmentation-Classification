"""Train-only synchronized image + mask augmentations; deterministic eval preprocessing.

Contract with :class:`birdseg.data.dataset.CUBDataset`:

* input ``image``: float32 HWC in [0, 1] (already resized)
* input ``mask``: float32 2-D binary {0, 1} (threshold >= 128 already applied)
* output ``image``: float32 HWC normalized with ImageNet mean/std
* output ``mask``: float32 2-D binary, spatially aligned with the image

Spatial transforms use Albumentations' dual ``image=..., mask=...`` API so the
same random parameters are applied to both; masks always use nearest-neighbour
interpolation. Color/noise transforms affect only the image.
"""
from __future__ import annotations

import albumentations as A
import cv2
import numpy as np

from ..config import AugmentationConfig, Config

# Allow get_transforms(cfg) with either the full Config or its augmentation section.
ConfigLike = Config | AugmentationConfig


def _aug_section(config: ConfigLike) -> AugmentationConfig:
    return config.augmentation if hasattr(config, "augmentation") else config


class TrainTransforms:
    """Random, mask-aligned augmentation followed by ImageNet normalization.

    Random spatial operations: horizontal flip (p=0.5), optional vertical flip,
    random scale in ``random_scale_range``, random rotation ±``random_rotate_limit``.
    Color operations: random brightness/contrast within the configured limits.
    Image-only Gaussian noise: ``gaussian_noise_sigma`` in [0, 1] pixel units.
    """

    def __init__(self, config: AugmentationConfig, seed: int | None = None):
        self.config = config
        self.enabled = bool(config.enabled)
        self.seed = seed
        self.mean = np.asarray(config.normalize.mean, dtype=np.float32).reshape(3)
        self.std = np.asarray(config.normalize.std, dtype=np.float32).reshape(3)
        self.noise_sigma = float(config.gaussian_noise_sigma) if self.enabled else 0.0
        self._noise_rng = np.random.default_rng(seed)

        transforms: list[A.BasicTransform] = []
        if self.enabled:
            if config.horizontal_flip:
                transforms.append(A.HorizontalFlip(p=0.5))
            if config.vertical_flip:
                transforms.append(A.VerticalFlip(p=0.5))

            scale_low, scale_high = (float(x) for x in config.random_scale_range)
            rotate_limit = float(config.random_rotate_limit)
            if rotate_limit > 0 or (scale_low, scale_high) != (1.0, 1.0):
                transforms.append(
                    A.Affine(
                        scale=(scale_low, scale_high),
                        rotate=(-rotate_limit, rotate_limit),
                        interpolation=cv2.INTER_LINEAR,
                        mask_interpolation=cv2.INTER_NEAREST,
                        border_mode=cv2.BORDER_REFLECT_101,
                        p=1.0,
                    )
                )

            brightness = float(config.random_brightness_limit)
            contrast = float(config.random_contrast_limit)
            if brightness > 0 or contrast > 0:
                transforms.append(
                    A.RandomBrightnessContrast(
                        brightness_limit=brightness,
                        contrast_limit=contrast,
                        p=0.8,
                    )
                )

        self._compose = A.Compose(transforms, seed=seed) if transforms else None

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        image = np.asarray(image, dtype=np.float32)
        mask = np.asarray(mask, dtype=np.float32)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected image (H, W, 3), got {image.shape}.")
        if mask.ndim != 2:
            raise ValueError(f"Expected mask (H, W), got {mask.shape}.")
        mask = (mask > 0.5).astype(np.float32)

        if self._compose is not None:
            out = self._compose(image=image, mask=mask)
            image = np.asarray(out["image"], dtype=np.float32)
            mask = np.asarray(out["mask"], dtype=np.float32)

        image = np.clip(image, 0.0, 1.0)
        if self.noise_sigma > 0:
            noise = self._noise_rng.normal(0.0, self.noise_sigma, image.shape).astype(np.float32)
            image = np.clip(image + noise, 0.0, 1.0)

        image = (image - self.mean) / self.std
        mask = (mask > 0.5).astype(np.float32)  # nearest-neighbour keeps it binary; enforce it
        return image.astype(np.float32), mask


class EvalTransforms:
    """Deterministic validation/test preprocessing: ImageNet normalize only."""

    def __init__(self, config: AugmentationConfig):
        self.mean = np.asarray(config.normalize.mean, dtype=np.float32).reshape(3)
        self.std = np.asarray(config.normalize.std, dtype=np.float32).reshape(3)

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        image = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
        mask = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
        image = (image - self.mean) / self.std
        return image.astype(np.float32), mask


# Names used in the plan / guidelines: val and test share the deterministic pipeline.
ValTransforms = EvalTransforms
TestTransforms = EvalTransforms


def get_transforms(
    config: ConfigLike,
    split: str = "train",
    seed: int | None = None,
):
    """Return the right transform callable for the split.

    ``config`` may be the full :class:`Config` or just its ``AugmentationConfig``.
    ``seed`` is optional and only used for reproducible augmentation on train
    (pass it in tests; normal training leaves it ``None`` for fresh randomness).
    """
    aug = _aug_section(config)
    split_name = str(split).lower()
    if split_name == "train":
        return TrainTransforms(aug, seed=seed)
    if split_name in ("val", "test"):
        return EvalTransforms(aug)
    raise ValueError(f"Unknown split '{split}'. Use train, val or test.")


__all__ = [
    "EvalTransforms",
    "TestTransforms",
    "TrainTransforms",
    "ValTransforms",
    "get_transforms",
]
