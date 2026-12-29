"""Typed configuration loading for the CSE428 bird project.

The configuration is split in two layers:

* ``configs/base.yaml`` - model hyperparameters shared by every machine
* ``configs/env_<env>.yaml`` - machine-specific paths, device and optional
  overrides (for example the local Arc B580 uses batch size 8 + bfloat16)

``load_config`` deep-merges the active environment's ``overrides`` on top of
the base config, applies optional CLI overrides, and returns dataclasses so
the rest of the code can use attributes (``cfg.training.batch_size``).
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .env import (
    PROJECT_ROOT,
    detect_environment,
    load_env_config,
    resolve_paths,
)


@dataclass
class DatasetConfig:
    name: str = "CUB_200_2011"
    num_classes: int = 200
    image_size: tuple[int, int] = (256, 256)
    mask_threshold: int = 128
    val_split: float = 0.15


@dataclass
class NormalizeConfig:
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class AugmentationConfig:
    enabled: bool = True
    factor: int = 3
    horizontal_flip: bool = True
    vertical_flip: bool = False
    random_rotate_limit: int = 15
    random_brightness_limit: float = 0.2
    random_contrast_limit: float = 0.2
    random_scale_range: tuple[float, float] = (0.8, 1.2)
    gaussian_noise_sigma: float = 0.01
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)


@dataclass
class ModelConfig:
    backbone: str = "unet"
    in_channels: int = 3
    seg_out_channels: int = 1
    features: list[int] = field(default_factory=lambda: [64, 128, 256, 512])
    classifier_dropout: float = 0.5
    pretrained_backbone: bool = True


@dataclass
class TrainingConfig:
    batch_size: int = 16
    num_epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = "adam"
    scheduler: str = "cosine"
    seg_loss_weight: float = 1.0
    cls_loss_weight: float = 0.5
    grad_accum_steps: int = 1
    amp: bool = True
    amp_dtype: str = "auto"
    early_stopping_patience: int = 10
    seed: int = 42
    num_workers: int = 4


@dataclass
class OutputConfig:
    run_name: str = "default"


@dataclass
class PathsConfig:
    data_root: Path = Path("./data/raw/CUB_200_2011")
    outputs_dir: Path = Path("./outputs")
    checkpoints_dir: Path = Path("./outputs/checkpoints")


@dataclass
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    environment: str = "local"
    device: str = "auto"
    device_index: int = 0
    paths: PathsConfig = field(default_factory=PathsConfig)


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise TypeError(f"YAML config must contain a mapping: {path}")
    return data


def _deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> None:
    """Recursively merge ``overlay`` into ``base`` in place."""
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _flatten_overrides(overrides: Mapping[str, Any], prefix: str = ""):
    for key, value in overrides.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _flatten_overrides(value, prefix=f"{dotted}.")
        else:
            yield dotted, value


def _apply_overrides(raw: dict[str, Any], overrides: Mapping[str, Any]) -> None:
    """Apply dotted/nested CLI overrides, refusing unknown keys."""
    for dotted, value in _flatten_overrides(overrides):
        parts = dotted.split(".")
        cursor: Any = raw
        for part in parts[:-1]:
            if not isinstance(cursor, dict) or part not in cursor:
                raise KeyError(f"Override '{dotted}': unknown config section '{part}'.")
            cursor = cursor[part]
        leaf = parts[-1]
        if not isinstance(cursor, dict) or leaf not in cursor:
            raise KeyError(f"Override '{dotted}': unknown config key.")
        cursor[leaf] = value


def _make_section(cls, raw: Mapping[str, Any] | None, nested: dict[str, type] | None = None):
    """Build a dataclass from a section dict, rejecting unknown keys."""
    if raw is None:
        data: dict[str, Any] = {}
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise ValueError(f"Config section for {cls.__name__} must be a mapping.")

    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in {cls.__name__}: {unknown}")

    if nested:
        for name, child_cls in nested.items():
            if name in data and isinstance(data[name], Mapping):
                data[name] = _make_section(child_cls, data[name])
    return cls(**data)


def _find_base_path(base_path: str | Path) -> Path:
    path = Path(base_path)
    if path.is_absolute():
        if path.exists():
            return path
        raise FileNotFoundError(f"Base config not found: {path}")

    for candidate in (path, PROJECT_ROOT / path):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Base config not found: {base_path}")


def load_config(
    base_path: str | Path = "configs/base.yaml",
    env: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    configs_dir: str | Path | None = None,
) -> Config:
    """Load base config + environment overrides + optional CLI overrides.

    Args:
        base_path: Path to ``base.yaml`` (relative paths also searched under
            the repository root).
        env: ``"local"``, ``"colab"`` or ``"kaggle"``. ``None`` auto-detects.
        overrides: Mapping of dotted keys or nested mappings, e.g.
            ``{"training.learning_rate": 0.0005, "training.num_epochs": 20}``.
            Values must already be the right type (CLI parsing handles strs).
        configs_dir: Folder containing ``env_*.yaml`` (defaults to repo configs).
    """
    env_name = (env or detect_environment()).strip().lower()

    base_file = _find_base_path(base_path)
    raw = copy.deepcopy(_read_yaml(base_file))

    env_cfg = load_env_config(env_name, configs_dir)
    env_overrides = env_cfg.get("overrides") or {}
    if not isinstance(env_overrides, Mapping):
        raise TypeError(f"'overrides' in env_{env_name}.yaml must be a mapping.")
    _deep_merge(raw, env_overrides)

    if overrides:
        _apply_overrides(raw, overrides)

    dataset = _make_section(DatasetConfig, raw.get("dataset"))
    dataset.image_size = tuple(int(x) for x in dataset.image_size)
    if len(dataset.image_size) != 2:
        raise ValueError("dataset.image_size must be [height, width].")
    if not 0 <= int(dataset.mask_threshold) <= 255:
        raise ValueError("dataset.mask_threshold must be within 0..255.")
    if not 0.0 < float(dataset.val_split) < 1.0:
        raise ValueError("dataset.val_split must be strictly between 0 and 1.")

    augmentation = _make_section(
        AugmentationConfig,
        raw.get("augmentation"),
        nested={"normalize": NormalizeConfig},
    )
    augmentation.random_scale_range = tuple(float(x) for x in augmentation.random_scale_range)
    if len(augmentation.random_scale_range) != 2:
        raise ValueError("augmentation.random_scale_range must have two values.")
    if len(augmentation.normalize.mean) != 3 or len(augmentation.normalize.std) != 3:
        raise ValueError("augmentation.normalize mean/std must have 3 channels.")
    if any(float(v) <= 0 for v in augmentation.normalize.std):
        raise ValueError("augmentation.normalize.std values must be > 0.")
    if int(augmentation.factor) < 1:
        raise ValueError("augmentation.factor must be >= 1.")
    scale_low, scale_high = augmentation.random_scale_range
    if scale_low <= 0 or scale_low > scale_high:
        raise ValueError(
            "augmentation.random_scale_range must satisfy 0 < low <= high."
        )
    for name in (
        "random_rotate_limit",
        "random_brightness_limit",
        "random_contrast_limit",
        "gaussian_noise_sigma",
    ):
        if float(getattr(augmentation, name)) < 0:
            raise ValueError(f"augmentation.{name} must be >= 0.")

    model = _make_section(ModelConfig, raw.get("model"))
    if not model.features:
        raise ValueError("model.features must not be empty.")

    training = _make_section(TrainingConfig, raw.get("training"))
    if int(training.batch_size) < 1 or int(training.num_epochs) < 1:
        raise ValueError("training.batch_size and training.num_epochs must be >= 1.")
    if float(training.learning_rate) <= 0:
        raise ValueError("training.learning_rate must be > 0.")
    if int(training.grad_accum_steps) < 1:
        raise ValueError("training.grad_accum_steps must be >= 1.")
    if str(training.optimizer).lower() not in {"adam", "adamw", "sgd"}:
        raise ValueError(f"Unknown optimizer '{training.optimizer}'.")
    if str(training.scheduler).lower() not in {"cosine", "step", "plateau", "none"}:
        raise ValueError(f"Unknown scheduler '{training.scheduler}'.")
    if int(training.early_stopping_patience) < 0:
        raise ValueError("training.early_stopping_patience must be >= 0.")
    if training.amp_dtype not in {"auto", "float16", "bfloat16", "fp16", "bf16"}:
        raise ValueError(f"Unsupported training.amp_dtype: {training.amp_dtype}")

    output = _make_section(OutputConfig, raw.get("output"))

    resolved_paths = resolve_paths(env_name, configs_dir)
    required_paths = {"data_root", "outputs_dir", "checkpoints_dir"}
    missing = sorted(required_paths - set(resolved_paths))
    if missing:
        raise ValueError(f"Environment '{env_name}' is missing path(s): {missing}")
    paths = PathsConfig(
        data_root=resolved_paths["data_root"],
        outputs_dir=resolved_paths["outputs_dir"],
        checkpoints_dir=resolved_paths["checkpoints_dir"],
    )

    device = str(env_cfg.get("device", "auto")).strip().lower()
    device_index = int(env_cfg.get("device_index", 0))
    if device not in {"auto", "xpu", "cuda", "cpu"}:
        raise ValueError(
            f"Environment '{env_name}' has invalid device '{device}'. "
            "Use one of: auto, xpu, cuda, cpu."
        )
    if device_index < 0:
        raise ValueError("device_index must be >= 0.")

    return Config(
        dataset=dataset,
        model=model,
        augmentation=augmentation,
        training=training,
        output=output,
        environment=env_name,
        device=device,
        device_index=device_index,
        paths=paths,
    )
