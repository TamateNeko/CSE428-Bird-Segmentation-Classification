"""CUB-200-2011 metadata loading and deterministic train/val/test splits.

The official archive provides a train/test split (``train_test_split.txt``).
We must NOT touch the official test split for training or model selection.
Instead we carve a *stratified* validation set out of the official training
images and store the final split once in ``data/interim/splits.csv`` so both
U-Net and Attention U-Net train and evaluate on exactly the same images.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..env import PROJECT_ROOT

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "interim" / "splits.csv"

REQUIRED_METADATA_FILES = (
    "classes.txt",
    "images.txt",
    "image_class_labels.txt",
    "train_test_split.txt",
    "bounding_boxes.txt",
)

MANIFEST_COLUMNS = ["image_id", "path", "class_id", "class_name", "split"]
VALID_SPLITS = ("train", "val", "test")

DATASET_HELP = (
    "Expected the extracted CUB-200-2011 folder at data/raw/CUB_200_2011 with: "
    "images/, segmentations/, classes.txt, images.txt, image_class_labels.txt, "
    "train_test_split.txt, bounding_boxes.txt. Download from "
    "https://www.vision.caltech.edu/datasets/cub_200_2011/"
)


def _as_dataset_root(root: str | Path) -> Path:
    root_path = Path(root)
    if not root_path.is_dir() and not root_path.is_absolute():
        candidate = PROJECT_ROOT / root_path
        if candidate.is_dir():
            return candidate
    return root_path


def _require_cub_layout(root: Path) -> None:
    missing = [name for name in REQUIRED_METADATA_FILES if not (root / name).is_file()]
    missing += [name + "/" for name in ("images", "segmentations") if not (root / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"CUB-200-2011 is not fully available at {root}. Missing: {missing}. {DATASET_HELP}"
        )


def _read_tsv(path: Path, names: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=names, engine="python")


def load_cub_metadata(root: str | Path, validate_files: bool = True) -> pd.DataFrame:
    """Load the CUB metadata into one tidy DataFrame (0-based ids).

    Columns
    -------
    image_id, path (relative to images/), class_id (0..199), class_name,
    is_train, bbox_x, bbox_y, bbox_w, bbox_h
    """
    root = _as_dataset_root(root)
    _require_cub_layout(root)

    classes = _read_tsv(root / "classes.txt", ["class_id_raw", "raw_name"])
    classes["class_id"] = classes["class_id_raw"].astype(int) - 1
    # e.g. "001.Black_footed_Albatross" -> "Black_footed_Albatross"
    classes["class_name"] = (
        classes["raw_name"].astype(str).str.replace(r"^\d+\.", "", regex=True).str.strip()
    )
    classes = classes[["class_id", "class_name"]]

    images = _read_tsv(root / "images.txt", ["image_id_raw", "path"])
    images["image_id"] = images["image_id_raw"].astype(int) - 1
    images = images[["image_id", "path"]]

    labels = _read_tsv(root / "image_class_labels.txt", ["image_id_raw", "class_id_raw"])
    labels["image_id"] = labels["image_id_raw"].astype(int) - 1
    labels["class_id"] = labels["class_id_raw"].astype(int) - 1
    labels = labels[["image_id", "class_id"]]

    official_split = _read_tsv(root / "train_test_split.txt", ["image_id_raw", "is_train"])
    official_split["image_id"] = official_split["image_id_raw"].astype(int) - 1
    official_split["is_train"] = official_split["is_train"].astype(int)
    official_split = official_split[["image_id", "is_train"]]

    bboxes = _read_tsv(
        root / "bounding_boxes.txt",
        ["image_id_raw", "bbox_x", "bbox_y", "bbox_w", "bbox_h"],
    )
    bboxes["image_id"] = bboxes["image_id_raw"].astype(int) - 1
    bboxes = bboxes[["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]]

    meta = images.merge(labels, on="image_id", how="outer", validate="one_to_one")
    meta = meta.merge(official_split, on="image_id", how="outer", validate="one_to_one")
    meta = meta.merge(bboxes, on="image_id", how="outer", validate="one_to_one")
    meta = meta.merge(classes, on="class_id", how="left", validate="many_to_one")
    meta = meta.sort_values("image_id").reset_index(drop=True)

    # ---- integrity checks on the metadata files ------------------------------
    if meta.isna().any().any():
        bad = meta.columns[meta.isna().any()].tolist()
        raise ValueError(f"CUB metadata has missing values after merging: {bad}")
    if len(meta) != len(images) or set(meta["image_id"]) != set(range(len(meta))):
        raise ValueError("CUB image ids are not unique/contiguous 0..N-1 after loading.")
    if sorted(classes["class_id"].unique().tolist()) != list(range(len(classes))):
        raise ValueError("CUB class ids are not contiguous 0..K-1.")
    if not meta["class_id"].between(0, len(classes) - 1).all():
        raise ValueError("CUB labels reference an unknown class id.")
    if not meta["is_train"].isin([0, 1]).all():
        raise ValueError("train_test_split.txt must only contain 0/1 flags.")
    # The numeric prefix of the folder name must agree with image_class_labels.txt
    folder_id = (
        meta["path"].str.split("/", n=1).str[0].str.split(".", n=1).str[0].astype(int) - 1
    )
    if not (folder_id == meta["class_id"]).all():
        raise ValueError("Class labels disagree with the class folder names.")
    if (meta["bbox_w"] <= 0).any() or (meta["bbox_h"] <= 0).any():
        raise ValueError("CUB bounding boxes must have positive width and height.")
    if meta["class_name"].isna().any():
        raise ValueError("Some images have no matching class name.")

    if validate_files:
        missing_images = [
            p for p in meta["path"] if not (root / "images" / p).is_file()
        ]
        missing_masks = [
            p
            for p in meta["path"]
            if not (root / "segmentations" / Path(p).with_suffix(".png")).is_file()
        ]
        if missing_images or missing_masks:
            raise FileNotFoundError(
                f"CUB files missing under {root}: "
                f"{len(missing_images)} image(s), {len(missing_masks)} segmentation mask(s). "
                f"First missing images: {missing_images[:3]}; masks: {missing_masks[:3]}. "
                f"{DATASET_HELP}"
            )

    return meta[
        [
            "image_id",
            "path",
            "class_id",
            "class_name",
            "is_train",
            "bbox_x",
            "bbox_y",
            "bbox_w",
            "bbox_h",
        ]
    ]


def build_split_manifest(
    root: str | Path,
    manifest_path: str | Path | None = None,
    val_split: float = 0.15,
    seed: int = 42,
    validate_files: bool = True,
) -> pd.DataFrame:
    """Create the stratified train/val/test manifest and write it to CSV.

    * official test images -> ``test`` (never used for training / model selection)
    * official train images -> stratified per-class split into ``train`` / ``val``
    * every class gets at least one validation image (fixed seed => reproducible)
    """
    if not 0.0 < float(val_split) < 1.0:
        raise ValueError("val_split must be strictly between 0 and 1.")
    root_path = _as_dataset_root(root)
    meta = load_cub_metadata(root_path, validate_files=validate_files)

    split = np.full(len(meta), "test", dtype=object)
    rng = np.random.default_rng(int(seed))
    test_flag = meta["is_train"].to_numpy() == 0
    split[test_flag] = "test"

    train_classes = sorted(meta.loc[meta["is_train"] == 1, "class_id"].unique().tolist())
    for class_id in train_classes:
        indices = meta.index[
            (meta["is_train"] == 1) & (meta["class_id"] == class_id)
        ].to_numpy()
        if len(indices) < 2:
            raise ValueError(
                f"Class id {class_id} has only {len(indices)} official-train image(s); "
                "cannot build both a train and a validation split."
            )
        shuffled = indices[rng.permutation(len(indices))]
        n_val = max(1, round(len(indices) * float(val_split)))
        n_val = min(n_val, len(indices) - 1)
        split[shuffled[:n_val]] = "val"
        split[shuffled[n_val:]] = "train"

    manifest = meta[["image_id", "path", "class_id", "class_name"]].copy()
    manifest["split"] = split
    manifest = manifest.sort_values("image_id").reset_index(drop=True)[MANIFEST_COLUMNS]

    validate_manifest(manifest, meta)

    if manifest_path is not None:
        out_path = Path(manifest_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        manifest.to_csv(tmp_path, index=False)
        os.replace(tmp_path, out_path)
    return manifest


def load_split_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """Read a previously written split manifest CSV."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    manifest = pd.read_csv(path)
    missing = [c for c in MANIFEST_COLUMNS if c not in manifest.columns]
    if missing:
        raise ValueError(f"Split manifest {path} is missing column(s): {missing}")
    manifest["image_id"] = manifest["image_id"].astype(int)
    manifest["class_id"] = manifest["class_id"].astype(int)
    return manifest


def validate_manifest(manifest: pd.DataFrame, meta: pd.DataFrame) -> None:
    """Ensure a manifest agrees with the official metadata and split rules."""
    missing = [c for c in MANIFEST_COLUMNS if c not in manifest.columns]
    if missing:
        raise ValueError(f"Manifest missing column(s): {missing}")
    if manifest[MANIFEST_COLUMNS].isna().any().any():
        raise ValueError("Manifest contains missing values.")
    if manifest["image_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate image ids.")
    if set(manifest["image_id"]) != set(meta["image_id"]):
        raise ValueError(
            "Manifest image ids do not match the dataset metadata. Delete the manifest and rebuild it."
        )
    if not manifest["split"].isin(VALID_SPLITS).all():
        raise ValueError(f"Manifest 'split' values must be in {VALID_SPLITS}.")

    merged = manifest.merge(
        meta[["image_id", "path", "class_id", "class_name", "is_train"]],
        on="image_id",
        how="left",
        suffixes=("", "_meta"),
        validate="one_to_one",
    )
    for column in ("path", "class_id", "class_name"):
        if not (merged[column].astype(str) == merged[column + "_meta"].astype(str)).all():
            raise ValueError(
                f"Manifest column '{column}' disagrees with CUB metadata. "
                "Delete the manifest and rebuild it."
            )
    if not (merged.loc[merged["is_train"] == 0, "split"] == "test").all():
        raise ValueError("Official test images must stay in the 'test' split.")
    if (merged.loc[merged["is_train"] == 1, "split"] == "test").any():
        raise ValueError("Official train images may only be in 'train' or 'val', never 'test'.")

    all_classes = set(meta["class_id"].unique())
    for wanted in ("train", "val"):
        have = set(merged.loc[merged["split"] == wanted, "class_id"])
        missing_classes = sorted(all_classes - have)
        if missing_classes:
            raise ValueError(
                f"Split '{wanted}' is missing {len(missing_classes)} class(es): "
                f"{missing_classes[:10]}. The split must be stratified over all classes."
            )


def ensure_split_manifest(
    root: str | Path,
    manifest_path: str | Path | None = None,
    val_split: float = 0.15,
    seed: int = 42,
    validate_files: bool = True,
) -> pd.DataFrame:
    """Return an existing validated manifest, or build it once if missing."""
    path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
    root_path = _as_dataset_root(root)
    meta = load_cub_metadata(root_path, validate_files=validate_files)
    if path.is_file():
        manifest = load_split_manifest(path)
        validate_manifest(manifest, meta)
        return manifest
    return build_split_manifest(
        root_path,
        manifest_path=path,
        val_split=val_split,
        seed=seed,
        validate_files=validate_files,
    )
