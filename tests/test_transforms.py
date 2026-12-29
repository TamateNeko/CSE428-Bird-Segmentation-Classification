"""Step 4 tests: augmentation pipeline, image/mask alignment, repeat factor."""
from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from birdseg.config import AugmentationConfig, Config
from birdseg.data.dataset import RepeatedDataset, get_dataloaders
from birdseg.data.manifest import build_split_manifest
from birdseg.data.transforms import (
    EvalTransforms,
    TrainTransforms,
    get_transforms,
)


def _example_image_mask(size=(64, 64)):
    mask = np.zeros(size, dtype=np.float32)
    mask[12:45, 18:46] = 1.0  # asymmetric rectangle
    image = np.full((size[0], size[1], 3), 0.1, dtype=np.float32)
    image[mask > 0.5] = np.array([0.2, 0.6, 0.9], dtype=np.float32)
    return image, mask


def test_eval_transforms_deterministic_normalize_only():
    aug = AugmentationConfig()
    tf = EvalTransforms(aug)
    image = np.full((8, 8, 3), 0.5, dtype=np.float32)
    mask = np.zeros((8, 8), dtype=np.float32)
    mask[2:5, 3:6] = 1.0

    out_img, out_mask = tf(image, mask)
    expected = (0.5 - np.array(aug.normalize.mean)) / np.array(aug.normalize.std)
    assert np.allclose(out_img, expected.reshape(1, 1, 3), atol=1e-6)
    assert out_img.dtype == np.float32
    assert np.array_equal(out_mask, mask)
    assert out_mask.dtype == np.float32

    again_img, again_mask = tf(image, mask)
    assert np.array_equal(out_img, again_img)
    assert np.array_equal(out_mask, again_mask)


def test_train_transforms_disabled_is_only_normalization():
    aug = AugmentationConfig(enabled=False)
    tf = TrainTransforms(aug, seed=7)
    image, mask = _example_image_mask()
    out_img, out_mask = tf(image, mask)
    a_img, a_mask = tf(image, mask)
    assert np.array_equal(out_img, a_img) and np.array_equal(out_mask, a_mask)
    assert np.array_equal(out_mask, mask)
    expected = (image - np.array(aug.normalize.mean)) / np.array(aug.normalize.std)
    assert np.allclose(out_img, expected, atol=1e-6)


def test_train_transforms_preserve_contract_and_randomize():
    rng = np.random.default_rng(0)
    image = rng.random((64, 64, 3)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[15:50, 20:55] = 1.0

    tf = TrainTransforms(AugmentationConfig(), seed=123)
    outputs = []
    for _ in range(4):
        out_img, out_mask = tf(image, mask)
        assert out_img.shape == image.shape and out_img.dtype == np.float32
        assert out_mask.shape == mask.shape and out_mask.dtype == np.float32
        assert np.isfinite(out_img).all()
        assert set(np.unique(out_mask).tolist()).issubset({0.0, 1.0})
        outputs.append((out_img, out_mask))

    # At least one random augmentation differs from the un-augmented normalized sample
    normalized_only = EvalTransforms(AugmentationConfig())(image, mask)[0]
    assert any(not np.allclose(out_img, normalized_only) for out_img, _ in outputs)


def test_spatial_flip_keeps_image_and_mask_aligned():
    aug = AugmentationConfig(
        horizontal_flip=True,
        vertical_flip=False,
        random_rotate_limit=0,
        random_scale_range=(1.0, 1.0),
        random_brightness_limit=0.0,
        random_contrast_limit=0.0,
        gaussian_noise_sigma=0.0,
    )
    tf = TrainTransforms(aug, seed=42)
    image, mask = _example_image_mask()
    mean = np.array(aug.normalize.mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(aug.normalize.std, dtype=np.float32).reshape(1, 1, 3)

    saw_flip = False
    for _ in range(12):
        out_img, out_mask = tf(image, mask)
        recovered = out_img * std + mean
        if np.allclose(out_mask, np.fliplr(mask)):
            saw_flip = True
            assert np.allclose(recovered, np.fliplr(image), atol=1e-5)
        else:
            assert np.allclose(out_mask, mask)
            assert np.allclose(recovered, image, atol=1e-5)
    assert saw_flip, "expected at least one horizontal flip in 12 draws"


def test_geometric_augmentation_keeps_bird_and_mask_correlated():
    aug = AugmentationConfig(
        horizontal_flip=True,
        vertical_flip=False,
        random_rotate_limit=15,
        random_scale_range=(0.8, 1.2),
        random_brightness_limit=0.0,
        random_contrast_limit=0.0,
        gaussian_noise_sigma=0.0,
    )
    tf = TrainTransforms(aug, seed=7)
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[15:50, 20:55] = 1.0
    image = np.repeat((mask * 0.8 + 0.1)[..., None], 3, axis=2).astype(np.float32)
    mean = np.array(aug.normalize.mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(aug.normalize.std, dtype=np.float32).reshape(1, 1, 3)

    for _ in range(6):
        out_img, out_mask = tf(image, mask)
        recovered = out_img * std + mean
        assert set(np.unique(out_mask).tolist()).issubset({0.0, 1.0})
        corr = np.corrcoef(recovered[..., 0].ravel(), out_mask.ravel())[0, 1]
        assert corr > 0.9


def test_get_transforms_factory():
    cfg = Config()
    assert isinstance(get_transforms(cfg, "train"), TrainTransforms)
    assert isinstance(get_transforms(cfg, "train", seed=42), TrainTransforms)
    assert isinstance(get_transforms(cfg, "val"), EvalTransforms)
    assert isinstance(get_transforms(cfg, "test"), EvalTransforms)
    assert isinstance(get_transforms(cfg.augmentation, "val"), EvalTransforms)
    with pytest.raises(ValueError):
        get_transforms(cfg, "not_a_split")


class _DummyDataset(Dataset):
    classes: ClassVar[dict[int, str]] = {0: "dummy"}

    def __len__(self):
        return 5

    def __getitem__(self, idx):
        return {"idx": idx}


def test_repeated_dataset_factor_and_delegation():
    base = _DummyDataset()
    rep = RepeatedDataset(base, factor=3)
    assert len(rep) == 15
    assert [rep[i]["idx"] for i in range(15)] == list(range(5)) * 3
    assert rep[14]["idx"] == 4 and rep[-1]["idx"] == 4
    assert rep.classes == {0: "dummy"}  # delegated to base dataset
    with pytest.raises(IndexError):
        _ = rep[15]
    with pytest.raises(ValueError):
        RepeatedDataset(base, factor=0)


def test_dataloaders_use_default_transforms_and_factor(mini_cub, tmp_path):
    manifest_path = tmp_path / "splits.csv"
    build_split_manifest(mini_cub, manifest_path, seed=42)

    cfg = Config()
    cfg.paths.data_root = mini_cub
    cfg.dataset.image_size = (32, 32)
    cfg.training.batch_size = 4
    cfg.training.num_workers = 0
    cfg.training.seed = 42
    cfg.device = "cpu"

    train_loader, val_loader, test_loader = get_dataloaders(
        cfg, manifest_path=manifest_path, pin_memory=False
    )
    assert isinstance(train_loader.dataset, RepeatedDataset)
    assert train_loader.dataset.factor == 3
    assert len(train_loader.dataset.dataset) == 28
    assert len(train_loader.dataset) == 84
    assert len(train_loader) == 21  # 84 / batch 4
    assert isinstance(train_loader.dataset.dataset.transform, TrainTransforms)
    assert isinstance(val_loader.dataset.transform, EvalTransforms)
    assert isinstance(test_loader.dataset.transform, EvalTransforms)
    assert len(val_loader) == 1 and len(test_loader) == 2

    batch = next(iter(train_loader))
    assert batch["image"].shape == (4, 3, 32, 32)
    assert batch["mask"].shape == (4, 1, 32, 32)
    assert set(batch["mask"].unique().tolist()).issubset({0.0, 1.0})

    # Validation is deterministic & not repeated
    v1 = next(iter(val_loader))
    v2 = next(iter(val_loader))
    assert torch.equal(v1["image"], v2["image"])
    assert torch.equal(v1["mask"], v2["mask"])
