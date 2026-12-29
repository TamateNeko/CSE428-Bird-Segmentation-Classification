# CSE428 Fall 2026 — Bird Segmentation & Classification

Course project on the [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) dataset.

**Goal:** segment the bird (binary mask, threshold 128) and classify the species (200 classes)
with a joint model — first a Base U-Net + classifier head, then an Attention U-Net + the same classifier head.

**Status:** ✅ Steps 0–10 complete — local Arc B580 XPU env, config, dataset, EDA, augmentation, Base U-Net, classifier head + joint model, losses, training engine, metrics/evaluation, and training CLI. Steps 11–14 not started yet.
The full module-by-module plan is in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

**Dataset ready locally:** CUB-200-2011 at `data/raw/CUB_200_2011/` — 11,788 images + 11,788 masks, 200 classes.
Manifest `data/interim/splits.csv`: **5,194 train / 800 val / 5,794 test** (official test untouched; all 200 classes have 4 val images).

**EDA:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) — executed with outputs: 200-class distribution, 3×3 red mask-overlay grid, raw uint8 vs binary mask at 128, mask coverage stats. Figures in `outputs/exports/eda/`.

**Augmentation (Step 4):** `src/birdseg/data/transforms.py` — Albumentations dual image+mask transforms (horizontal flip, affine scale/rotate, brightness/contrast, image-only Gaussian noise) + ImageNet normalization; train-only `RepeatedDataset` factor 3; 15 tests pass.

**Base U-Net (Step 5):** `src/birdseg/models/unet.py` — `DoubleConv`/`DownBlock`/`UpBlock`/`UNet`; 31.38M params; raw logits; encoder bottleneck features `(B,1024)`. Tests: 22 passed.

**Joint training (Steps 6–10):** `models/heads.py` + `models/build.py` (UNetWithClassifier, 32.09M params) · `engine/losses.py` · `engine/metrics.py` + `evaluate.py` · `engine/train.py` (AMP, grad accumulation, checkpoints, resume) · `cli/train.py`. Smoke-tested on the B580 XPU: 2 epochs + resume to epoch 3. Tests: 35 passed.

```powershell
.\.venv\Scripts\python.exe -m birdseg.cli.train --env local   # full training on the Arc B580
```

**Final deliverable (planned, Step 15):** `notebooks/CSE428_Final_Project.ipynb` — one self-contained, upload-and-Run-All notebook for Colab/Kaggle containing setup, data, EDA, augmentation, Base U-Net, metrics, Attention U-Net, comparison and demo.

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
