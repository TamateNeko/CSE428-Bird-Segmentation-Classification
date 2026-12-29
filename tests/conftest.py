"""Shared pytest fixtures: a tiny synthetic CUB-200-2011 directory tree."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def mini_cub(tmp_path: Path) -> Path:
    """Create a 4-class x 10-image CUB-like tree (8 official train, 2 test each).

    Masks contain grayscale values 127 / 128 / 255 so the >=128 threshold is
    exercised exactly at the boundary.
    """
    root = tmp_path / "CUB_200_2011"
    (root / "images").mkdir(parents=True)
    (root / "segmentations").mkdir(parents=True)

    num_classes, per_class = 4, 10
    image_w, image_h = 64, 48
    class_lines, image_lines, label_lines, split_lines, bbox_lines = [], [], [], [], []
    image_id = 0

    for class_idx in range(num_classes):
        folder = f"{class_idx + 1:03d}.Class_{class_idx}"
        class_lines.append(f"{class_idx + 1} {folder}")
        (root / "images" / folder).mkdir(parents=True, exist_ok=True)
        (root / "segmentations" / folder).mkdir(parents=True, exist_ok=True)

        for j in range(per_class):
            image_id += 1
            rel_jpg = f"{folder}/img_{j:04d}.jpg"
            rel_png = f"{folder}/img_{j:04d}.png"

            # Simple deterministic RGB gradient (content does not matter for the loader test).
            yy, xx = np.mgrid[0:image_h, 0:image_w]
            rgb = np.stack(
                [
                    (xx * (class_idx + 1) + j * 5) % 256,
                    (yy * 3 + class_idx * 40) % 256,
                    ((xx + yy) + j * 9) % 256,
                ],
                axis=-1,
            ).astype(np.uint8)
            Image.fromarray(rgb, mode="RGB").save(root / "images" / rel_jpg, quality=95)

            # top third: 127 (<128 -> background), middle: 128, bottom: 255 (>=128 -> bird)
            mask = np.zeros((image_h, image_w), dtype=np.uint8)
            mask[: image_h // 3, :] = 127
            mask[image_h // 3 : 2 * image_h // 3, :] = 128
            mask[2 * image_h // 3 :, :] = 255
            Image.fromarray(mask, mode="L").save(root / "segmentations" / rel_png)

            image_lines.append(f"{image_id} {rel_jpg}")
            label_lines.append(f"{image_id} {class_idx + 1}")
            split_lines.append(f"{image_id} {1 if j < 8 else 0}")
            bbox_lines.append(f"{image_id} 4.0 3.0 40.0 30.0")

    (root / "classes.txt").write_text("\n".join(class_lines) + "\n", encoding="utf-8")
    (root / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    (root / "image_class_labels.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    (root / "train_test_split.txt").write_text("\n".join(split_lines) + "\n", encoding="utf-8")
    (root / "bounding_boxes.txt").write_text("\n".join(bbox_lines) + "\n", encoding="utf-8")

    return root
