# CSE428 Fall 2026 — Bird Segmentation & Classification

Course project on the [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) dataset.

**Goal:** segment the bird (binary mask, threshold 128) and classify the species (200 classes)
with a joint model — first a Base U-Net + classifier head, then an Attention U-Net + the same classifier head.

**Status:** ✅ Steps 0–1 complete (environment setup on the local Intel Arc B580, plus `env.py` + `config.py`); Steps 2–14 not started yet.
The full module-by-module plan is in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Compute targets (same code, three devices)

| Where | GPU | PyTorch build | `device` | AMP |
|---|---|---|---|---|
| **Local (Windows 11)** | Intel Arc B580 (12 GB, Battlemage) | XPU wheels: `pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu` | `xpu` | bfloat16, no GradScaler |
| **Google Colab** | NVIDIA T4 / L4 / A100 | CUDA torch preinstalled — don't reinstall | `cuda` | float16 + GradScaler |
| **Kaggle** | NVIDIA T4 / P100 | CUDA torch preinstalled — don't reinstall | `cuda` | float16 + GradScaler |

- Local setup: `powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1` (Python 3.13 `.venv` + XPU wheels).
- Colab / Kaggle: `bash scripts/setup_env.sh` (keeps preinstalled CUDA torch).
- No `.cuda()` in code: everything uses `.to(device)` and `torch.autocast(device_type=device.type, ...)`.
- Official PyTorch Intel GPU docs: https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html

**Verified locally:** Python 3.13.14 · torch 2.16.0+xpu · torchvision 0.29.2+xpu · `torch.xpu.is_available() == True`
· Intel(R) Arc(TM) B580 Graphics (11,875 MB) · XPU matmul and bfloat16 autocast forward/backward/optimizer step passed.

## Repository layout

```
configs/          base.yaml + per-environment overrides (local / colab / kaggle)
data/             raw CUB data, interim manifests, processed artifacts (gitignored)
notebooks/        thin runner notebooks (EDA, presentation)
src/birdseg/      installable package (data, models, engine, cli)
scripts/          setup / sync helpers
tests/            unit + smoke tests
outputs/          runs, checkpoints, exports (gitignored)
```

## Quick reference

- Dataset: https://www.vision.caltech.edu/datasets/cub_200_2011/
- U-Net paper: https://arxiv.org/abs/1505.04597
- Attention U-Net paper: https://arxiv.org/abs/1804.03999
- Project guidelines: `CSE428 Fall 26 Project Guidelines.pdf`
