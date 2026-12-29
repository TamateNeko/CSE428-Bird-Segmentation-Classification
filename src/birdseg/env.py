"""Machine / accelerator helpers for the CSE428 bird project.

This is the single place that knows *where* we are running:

* ``local``  - Windows 11 + Intel Arc B580 through PyTorch's XPU backend
* ``colab``  - Google Colab with a CUDA GPU
* ``kaggle`` - Kaggle Notebooks with a CUDA GPU

The rest of the package stays device-agnostic and calls the helpers here
instead of hard-coding ``.cuda()`` or ``.xpu()``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# src/birdseg/env.py -> parents[0] = birdseg, [1] = src, [2] = repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"

ENV_CONFIG_FILES = {
    "local": "env_local.yaml",
    "colab": "env_colab.yaml",
    "kaggle": "env_kaggle.yaml",
}


def _normalise_env_name(env_name: str | None) -> str:
    name = (env_name or detect_environment()).strip().lower()
    if name not in ENV_CONFIG_FILES:
        raise ValueError(
            f"Unknown environment '{name}'. Expected one of: {sorted(ENV_CONFIG_FILES)}"
        )
    return name


def detect_environment() -> str:
    """Detect the current runtime: ``local``, ``colab`` or ``kaggle``.

    An explicit ``BIRDSEG_ENV`` environment variable wins (useful for tests
    and for forcing an environment on an unusual host).
    """
    override = os.environ.get("BIRDSEG_ENV")
    if override:
        name = override.strip().lower()
        if name not in ENV_CONFIG_FILES:
            raise ValueError(
                f"BIRDSEG_ENV='{override}' is invalid. "
                f"Expected one of: {sorted(ENV_CONFIG_FILES)}"
            )
        return name

    if Path("/content").exists():
        return "colab"
    if Path("/kaggle").exists():
        return "kaggle"
    return "local"


def load_env_config(
    env_name: str | None = None,
    configs_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load ``configs/env_<env_name>.yaml`` as a dictionary."""
    name = _normalise_env_name(env_name)
    directory = Path(configs_dir) if configs_dir is not None else CONFIGS_DIR
    path = directory / ENV_CONFIG_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Environment config not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Environment config must be a mapping: {path}")
    return data


def resolve_paths(
    env_name: str | None = None,
    configs_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Return absolute paths from the active environment config.

    Relative paths (the local config) are anchored at the repository root so
    scripts work regardless of the current working directory. Absolute paths
    (Colab / Kaggle) are returned unchanged (resolved).
    """
    env_cfg = load_env_config(env_name, configs_dir)
    raw_paths = env_cfg.get("paths")
    if not isinstance(raw_paths, dict):
        raise TypeError("Environment config is missing a 'paths' mapping.")

    resolved: dict[str, Path] = {}
    for key, raw_value in raw_paths.items():
        if not isinstance(raw_value, (str, os.PathLike)):
            raise TypeError(f"Path '{key}' must be a string, got {type(raw_value).__name__}.")
        expanded = Path(os.path.expandvars(str(raw_value))).expanduser()
        if not expanded.is_absolute():
            expanded = PROJECT_ROOT / expanded
        resolved[key] = expanded.resolve()
    return resolved


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on machine setup
        raise ImportError(
            "PyTorch is not installed in this environment. "
            "Run scripts/setup_env.ps1 (Windows + Arc B580, XPU build) "
            "or scripts/setup_env.sh (Colab/Kaggle, CUDA)."
        ) from exc
    return torch


def resolve_device(name: str = "auto", index: int = 0):
    """Resolve a device string to a :class:`torch.device`.

    ``auto`` prefers CUDA -> XPU -> CPU. Explicit ``cuda`` / ``xpu`` requests
    fail with an actionable message when that accelerator is unavailable
    (instead of silently falling back to CPU).
    """
    torch = _require_torch()
    device_name = (name or "auto").strip().lower()
    device_index = int(index)
    if device_index < 0:
        raise ValueError(f"Device index must be >= 0, got {device_index}")

    if device_name == "cpu":
        return torch.device("cpu")

    if device_name == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device_name = "xpu"
        else:
            return torch.device("cpu")

    if device_name == "xpu":
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError(
                "XPU device requested but torch.xpu.is_available() is False. "
                "Install the Intel GPU wheel "
                "(`pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu`) "
                "and update the Intel Arc B580 graphics driver on Windows 11."
            )
        count = torch.xpu.device_count()
        if device_index >= count:
            raise ValueError(
                f"Requested xpu:{device_index} but only {count} Intel XPU device(s) were found."
            )
        return torch.device("xpu", device_index)

    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested but torch.cuda.is_available() is False. "
                "On Colab/Kaggle enable a GPU runtime; on an NVIDIA machine install a CUDA torch build."
            )
        count = torch.cuda.device_count()
        if device_index >= count:
            raise ValueError(
                f"Requested cuda:{device_index} but only {count} CUDA device(s) were found."
            )
        return torch.device("cuda", device_index)

    raise ValueError(f"Unknown device '{name}'. Use one of: auto, xpu, cuda, cpu.")


def autocast_settings(
    device,
    amp: bool = True,
    amp_dtype: str = "auto",
):
    """Return ``(enabled, dtype, use_grad_scaler)`` for mixed precision.

    Policy used by the training engine:

    * Intel XPU (local Arc B580): ``bfloat16`` autocast, no GradScaler by default
    * CUDA (Colab / Kaggle): ``float16`` autocast + GradScaler by default
    * CPU: AMP disabled

    ``amp_dtype`` may explicitly be ``"float16"`` or ``"bfloat16"`` (aliases
    ``fp16`` / ``bf16`` accepted). Float16 uses a GradScaler; bfloat16 does not.
    """
    torch = _require_torch()
    dev = torch.device(device) if isinstance(device, str) else device
    key = (amp_dtype or "auto").strip().lower()
    allowed = {"auto", "float16", "bfloat16", "fp16", "bf16"}
    if key not in allowed:
        raise ValueError(f"Unsupported amp_dtype '{amp_dtype}'. Use auto, float16 or bfloat16.")

    if not amp or dev.type == "cpu":
        return False, None, False

    if dev.type == "xpu":
        dtype = torch.bfloat16 if key == "auto" else (
            torch.float16 if key in ("float16", "fp16") else torch.bfloat16
        )
    elif dev.type == "cuda":
        dtype = torch.float16 if key == "auto" else (
            torch.float16 if key in ("float16", "fp16") else torch.bfloat16
        )
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise ValueError(
                "bfloat16 autocast was requested but this CUDA GPU does not support it. "
                "Use amp_dtype: float16."
            )
    else:
        raise ValueError(
            f"AMP is only configured for xpu, cuda and cpu; got device type '{dev.type}'."
        )

    use_grad_scaler = dtype == torch.float16
    return True, dtype, use_grad_scaler


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, PyTorch and CUDA/XPU RNGs where available."""
    import random

    import numpy as np

    torch = _require_torch()
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available() and hasattr(torch.xpu, "manual_seed_all"):
        torch.xpu.manual_seed_all(seed)
