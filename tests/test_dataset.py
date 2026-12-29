"""Step 2 tests: CUB metadata, split manifest and CUBDataset."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from birdseg.config import Config
from birdseg.data.dataset import CUBDataset, get_dataloaders
from birdseg.data.manifest import (
    MANIFEST_COLUMNS,
    build_split_manifest,
    ensure_split_manifest,
    load_cub_metadata,
    validate_manifest,
)


def test_metadata_columns_and_zero_based_ids(mini_cub):
    meta = load_cub_metadata(mini_cub)
    assert len(meta) == 40
    assert meta["image_id"].tolist() == list(range(40))
    assert meta["class_id"].nunique() == 4
    assert meta["class_name"].iloc[0] == "Class_0"
    assert meta["bbox_w"].iloc[0] == 40.0
    assert meta["is_train"].sum() == 32


def test_manifest_is_stratified_and_deterministic(mini_cub, tmp_path):
    p1 = tmp_path / "a" / "splits.csv"
    p2 = tmp_path / "b" / "splits.csv"
    m1 = build_split_manifest(mini_cub, p1, val_split=0.15, seed=42)
    m2 = build_split_manifest(mini_cub, p2, val_split=0.15, seed=42)

    assert list(m1.columns) == MANIFEST_COLUMNS
    assert m1.equals(m2)  # same seed => identical split
    # official test = last 2 of each class -> 8 rows; must stay "test"
    official_test_ids = m1.loc[m1["split"] == "test", "image_id"].tolist()
    assert len(official_test_ids) == 8
    assert set(official_test_ids) == {
        c * 10 + j for c in range(4) for j in (8, 9)
    }
    # round(8 * 0.15) = 1 val image per class
    assert (m1["split"] == "val").sum() == 4
    assert m1.groupby("split").size().to_dict() == {"test": 8, "train": 28, "val": 4}
    assert (m1.groupby(["class_id", "split"]).size().unstack(fill_value=0) > 0).all().all()
    assert p1.is_file()


def test_manifest_rejects_corruption_and_reuses_existing(mini_cub, tmp_path):
    path = tmp_path / "splits.csv"
    manifest = build_split_manifest(mini_cub, path, seed=42)
    meta = load_cub_metadata(mini_cub)

    # existing manifest is reused unchanged
    assert ensure_split_manifest(mini_cub, path).equals(manifest)

    # Moving an official test image into train must be rejected
    bad = manifest.copy()
    bad.loc[bad["image_id"] == 8, "split"] = "train"  # image 8 is class 0 test image
    with pytest.raises(ValueError, match="Official test images must stay"):
        validate_manifest(bad, meta)


def test_dataset_sample_shapes_binary_mask_and_threshold(mini_cub, tmp_path):
    manifest_path = tmp_path / "splits.csv"
    build_split_manifest(mini_cub, manifest_path, seed=42)
    ds = CUBDataset(
        mini_cub,
        split="train",
        image_size=(32, 32),
        mask_threshold=128,
        manifest_path=manifest_path,
    )
    assert len(ds) == 28
    assert ds.num_classes == 4
    assert ds.classes[0] == "Class_0"

    sample = ds[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["image"].dtype == torch.float32
    assert 0.0 <= float(sample["image"].min()) and float(sample["image"].max()) <= 1.0
    assert sample["mask"].shape == (1, 32, 32)
    assert sample["mask"].dtype == torch.float32
    assert set(sample["mask"].unique().tolist()) == {0.0, 1.0}
    assert int(sample["label"]) in range(4)
    assert isinstance(sample["class_name"], str)
    assert len(sample["bbox"]) == 4

    # Threshold boundary: source rows are 127 / 128 / 255 -> top rows must be 0.
    assert float(sample["mask"][0, 0, 0]) == 0.0
    assert float(sample["mask"][0, -1, 0]) == 1.0


def test_dataset_splits_class_distribution_and_helpers(mini_cub, tmp_path):
    manifest_path = tmp_path / "splits.csv"
    build_split_manifest(mini_cub, manifest_path, seed=42)
    ds_train = CUBDataset(mini_cub, split="train", image_size=(32, 32), manifest_path=manifest_path)
    dist = ds_train.get_class_distribution()
    assert len(dist) == 4 and dist.sum() == 28 and (dist == 7).all()

    ds_val = CUBDataset(mini_cub, split="val", image_size=(32, 32), manifest_path=manifest_path)
    ds_test = CUBDataset(mini_cub, split="test", image_size=(32, 32), manifest_path=manifest_path)
    ids = [set(d.df["image_id"]) for d in (ds_train, ds_val, ds_test)]
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])
    assert len(ds_val) == 4 and len(ds_test) == 8

    a = ds_val.get_random_samples(4, seed=7)
    b = ds_val.get_random_samples(4, seed=7)
    assert [s["image_id"] for s in a] == [s["image_id"] for s in b]
    with pytest.raises(ValueError):
        ds_val.get_random_samples(99)
    with pytest.raises(ValueError):
        CUBDataset(mini_cub, split="bogus", manifest_path=manifest_path)


def test_transform_hook_keeps_image_and_mask_aligned(mini_cub, tmp_path):
    manifest_path = tmp_path / "splits.csv"
    build_split_manifest(mini_cub, manifest_path, seed=42)
    plain = CUBDataset(mini_cub, "val", image_size=(32, 32), manifest_path=manifest_path)
    flipped = CUBDataset(
        mini_cub,
        "val",
        image_size=(32, 32),
        manifest_path=manifest_path,
        transform=lambda im, mask: (np.fliplr(im).copy(), np.fliplr(mask).copy()),
    )
    s0, s1 = plain[0], flipped[0]
    assert torch.allclose(s0["image"].flip(-1), s1["image"])
    assert torch.equal(s0["mask"].flip(-1), s1["mask"])


def test_get_dataloaders_batches(mini_cub, tmp_path):
    manifest_path = tmp_path / "splits.csv"
    build_split_manifest(mini_cub, manifest_path, seed=42)

    cfg = Config()
    cfg.paths.data_root = mini_cub
    cfg.dataset.image_size = (32, 32)
    cfg.training.batch_size = 4
    cfg.training.num_workers = 0
    cfg.training.seed = 42
    cfg.device = "cpu"
    cfg.augmentation.factor = 1  # isolate batching from the Step 4 repeat factor

    train_loader, val_loader, test_loader = get_dataloaders(
        cfg, manifest_path=manifest_path, pin_memory=False
    )
    assert isinstance(train_loader, DataLoader)
    assert len(train_loader) == 7  # 28 train / batch 4
    assert len(val_loader) == 1   # 4 val / batch 4
    assert len(test_loader) == 2  # 8 test / batch 4

    batch = next(iter(train_loader))
    assert batch["image"].shape == (4, 3, 32, 32)
    assert batch["mask"].shape == (4, 1, 32, 32)
    assert batch["label"].shape == (4,)
    assert set(batch["mask"].unique().tolist()).issubset({0.0, 1.0})
