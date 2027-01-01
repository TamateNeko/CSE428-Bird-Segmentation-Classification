# CSE428 Fall 2026 — Bird Segmentation & Classification

Course project on the [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) dataset.

**Goal:** segment the bird (binary mask, threshold 128) and classify the species (200 classes)
with a joint model — first a Base U-Net + classifier head, then an Attention U-Net + the same classifier head.

**Status:** ✅ Complete — full 50-epoch runs finished for both main models (Base U-Net **mIoU 0.7852 / top-1 40.37%**, Attention U-Net **mIoU 0.8017 / top-1 45.01%**; 8.67 h total on the Arc B580), all required figures/metrics saved, and the finalized **With Bonus Tasks** notebook (Bonus A/B/C + copied main-run artifacts + RTX 4070 8 GB support) is ready to Run All in its own folder.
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

**Attention U-Net (Step 11):** `models/attention_unet.py` — attention gates on all 4 skip connections + same classifier head; 32.62M params; smoke-trained on XPU.

**Demo & reporting (Steps 12–14):** `cli/infer.py` (checkpoint → 3-panel required figure) · `engine/reporting.py` + `plot_training_curves` / `plot_confusion_matrix_heatmap` · [notebooks/04_results.ipynb](notebooks/04_results.ipynb) is an optional CLI-layout template, now marked superseded by the fully executed final notebook. Tests: **45 passed**.

**Final deliverable — Step 15:** [notebooks/CSE428_Final_Project.ipynb](notebooks/CSE428_Final_Project.ipynb) — one self-contained, upload-and-Run-All notebook for Colab/Kaggle containing setup, data, EDA, augmentation, Base U-Net, metrics, Attention U-Net, comparison and demo. 48 cells, all code inline (no `birdseg` imports), default 50 epochs per model, `CSE428_SMOKE=1` quick mode. Every code cell has an inline markdown explanation; the companion [CSE428_Final_Project_CELL_GUIDE.md](notebooks/CSE428_Final_Project_CELL_GUIDE.md) explains all 48 cells. Smoke test via nbclient on XPU: 22.8 s, 0 errors.

### Final main-model results (50 epochs each, Arc B580, executed in the original notebook)

| Test metric | Base U-Net | Attention U-Net |
|---|---:|---:|
| mIoU (mean per-image foreground bird IoU) | 0.7852 | **0.8017** |
| Mean Dice | 0.8699 | **0.8815** |
| Top-1 accuracy | 0.4037 | **0.4501** |
| Top-5 accuracy | 0.7297 | **0.7770** |
| Macro precision | 0.4026 | **0.4496** |
| Macro recall | 0.4060 | **0.4510** |
| Macro F1 | 0.3903 | **0.4388** |
| Test loss | 1.2755 | **1.1425** |
| Training time | 14,923.3 s (4.15 h) | 16,277.5 s (4.52 h) |
| Best epoch | 48 | 49 |

Total training time: **31,200.8 s ≈ 8.67 h**; test evaluation took 45.4 s / 46.4 s. Checkpoints: `notebooks/outputs/checkpoints/{unet_best,attention_unet_best}.pt`. Figures and metrics: `notebooks/outputs/runs/`, `notebooks/outputs/figures/`, `notebooks/outputs/comparison_table.csv`.

### Finalized bonus deliverable — dedicated folder

[notebooks/CSE428_Final_Project_With_Bonus_Tasks/](notebooks/CSE428_Final_Project_With_Bonus_Tasks/) contains:
- `CSE428_Final_Project - With Bonus Tasks.ipynb` — 71 cells: the complete main notebook + Bonus A (MobileNetV2 / EfficientNet-B0 / DenseNet-121 linear-probe comparison), Bonus B (optimizer × learning-rate sweep), Bonus C (EfficientNet/BiFPN decoder) + an RTX appendix. **Default `RETRAIN_MAIN_MODELS=False`** loads the copied main-history/metrics/checkpoints instead of retraining the two U-Nets (Run All verified: main part finishes in ~18 s, 0 errors). Set `CSE428_RETRAIN_MAIN=1` to retrain them.
- `CSE428_Final_Project_WITH_BONUS_TASKS_CELL_GUIDE.md` — cell-by-cell guide for all 71 cells.
- `outputs/` — copied main-run checkpoints/histories/metrics/figures; Bonus A/B/C outputs regenerate into `outputs/bonus/` when Run All runs.
- A local `README.md` with run, RTX 4070 8 GB and output instructions.

**Bonus caveats (important for the viva):** Bonus A/B use **frozen ImageNet-pretrained classifiers + linear probes**, not from-scratch U-Nets, so they are a transfer-learning comparison; they reach ≈74.7% top-1 (EfficientNet-B0) vs 45.0% for the from-scratch Attention U-Net. Bonus B tunes only a linear head (best Adam, lr≈0.005, ≈76.0% top-1), not the U-Net. Bonus C is a complete BiFPN/EfficientDet-style decoder warm-started from the Base U-Net encoder and fine-tuned only **3 epochs** — not a like-for-like 50-epoch comparison. Bonus A/B first-run numbers are from the earlier manual run; Bonus C was structurally fixed (dead bottom-up branches removed: 27,284,965 params, all params receive gradients) and its final numbers come from your fresh Run All.

## Compute targets (same code, three devices)

| Where | GPU | PyTorch build | `device` | AMP |
|---|---|---|---|---|
| **Local (Windows 11)** | Intel Arc B580 (12 GB, Battlemage) | XPU wheels: `pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu` | `xpu` | bfloat16, no GradScaler |
| **Google Colab** | NVIDIA T4 / L4 / A100 | CUDA torch preinstalled — don't reinstall | `cuda` | float16 + GradScaler |
| **Kaggle** | NVIDIA T4 / P100 | CUDA torch preinstalled — don't reinstall | `cuda` | float16 + GradScaler |
| **Local NVIDIA RTX 4070 8 GB** | NVIDIA RTX 4070 (8 GB) | CUDA wheels: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` | `cuda` | float16 + GradScaler; batch auto-set to **8** (<10 GB VRAM), Bonus C batch **4** |

- Local setup: `powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1` (Python 3.13 `.venv` + XPU wheels).
- Colab / Kaggle: `bash scripts/setup_env.sh` (keeps preinstalled CUDA torch).
- No `.cuda()` in code: everything uses `.to(device)` and `torch.autocast(device_type=device.type, ...)`.
- Official PyTorch Intel GPU docs: https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html
- RTX 4070 instructions are in the notebook's final appendix (“Running on NVIDIA RTX 4070 8 GB”) and the folder README; the default Run All does **not** retrain the main U-Nets.

**Verified locally:** Python 3.13.14 · torch 2.16.0+xpu · torchvision 0.29.2+xpu · `torch.xpu.is_available() == True`
· Intel(R) Arc(TM) B580 Graphics (11,875 MB) · XPU matmul and bfloat16 autocast forward/backward/optimizer step passed.

**B580 batch-size note (measured):** Attention U-Net at 256×256 bf16 peaks at ~2.99 GiB allocated (bs8), 5.68 GiB (bs16), 8.56 GiB (bs24), 10.93 GiB (bs32); throughput is best around bs8–12 (~60 img/s), bs16 is slightly slower, bs24 leaves ~0.5 GiB free and bs32 thrashes. Local batch 8 is kept for speed + headroom; 2 DataLoader workers already supply ~259 img/s (CPU Ryzen 5 7500F) so they are not the bottleneck.

## Repository layout

```
configs/          base.yaml + per-environment overrides (local / colab / kaggle)
data/             raw CUB data, interim manifests, processed artifacts (gitignored)
notebooks/        thin runner notebooks (EDA, presentation) + final notebooks (main and With Bonus Tasks folder)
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
