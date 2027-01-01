# CSE428 Implementation Plan — Step by Step

> **How to use this document:** Each step is self-contained. Complete one step, verify it works, then move to the next. Every step tells you *what file(s) to create*, *what it does*, *why*, and *how to test it*.

---

## Status Snapshot (after Step 15)

| Item | State |
|------|-------|
| Skeleton folders + `.gitkeep` placeholders | ✅ Done |
| `configs/base.yaml` + local / colab / kaggle env configs | ✅ Done — local **xpu** (B580), colab/kaggle **cuda**, local overrides (batch 8, 2 workers, bf16) |
| `pyproject.toml`, `.gitignore`, package `__init__.py` markers | ✅ Done (audit fixes applied) |
| `README.md`, `IMPLEMENTATION_PLAN.md` | ✅ Done |
| Local git repo + GitHub remote | ✅ Already initialized/pushed by owner (initial skeleton commit `c57bd8a`) |
| **Step 0 — environment setup** | ✅ **Verified**: Python 3.13.14 `.venv`, **torch 2.16.0+xpu**, **torchvision 0.29.2+xpu**, `torch.xpu.is_available() == True`, **Intel(R) Arc(TM) B580 Graphics** (11,875 MB), XPU matmul + **bf16 autocast forward/backward/step** passed |
| **Step 1 — config & environment detection** | ✅ **Verified**: `src/birdseg/env.py` + `src/birdseg/config.py` implemented; local auto-load = xpu/batch 8/bf16, colab+kaggle = cuda/batch 16, dotted+nested overrides work, devices resolve `xpu:0`, AMP returns bf16/no-scaler on XPU and fp16/scaler on CUDA |
| **CUB-200-2011 dataset (local)** | ✅ Downloaded & extracted: **11,788 images + 11,788 masks**, 200 classes; split manifest `data/interim/splits.csv` built |
| **Step 2 — dataset + mask processing** | ✅ **Verified** on synthetic mini-CUB (**7 pytest tests pass**) and real data: train **5,194** / val **800** / test **5,794**; masks binary at threshold ≥128; real DataLoader batch `(8,3,256,256)` + `(8,1,256,256)` works with 2 workers on Windows |
| **Step 3 — EDA notebook** | ✅ **Executed end-to-end**: `notebooks/01_eda.ipynb` (14 cells, outputs embedded), `engine/visualize.py` EDA helpers, 4 figures in `outputs/exports/eda/`; 200-class distribution, required 3×3 red-overlay grid, raw-vs-binary mask proof, mask coverage over all 5,194 train masks |
| **Step 4 — augmentation / transforms** | ✅ **Verified**: `data/transforms.py` (Albumentations dual image+mask, ImageNet normalization) + `RepeatedDataset` factor 3 integrated into `get_dataloaders`; **15 pytest tests pass**; real data: train loader 15,582 samples → 1,947 batches, val 100, test 725; masks stay binary & aligned |
| **Step 5 — Base U-Net** | ✅ **Verified**: `models/unet.py` (`DoubleConv`, `DownBlock`, `UpBlock`, `UNet`) + exports; **31,384,833 params (31.4M)**; raw logits; `get_encoder_features` → `(B,1024)`; **22 pytest tests pass**; XPU bf16 batch-8 fwd/bwd/Adam OK (peak 2.25 GiB, ~0.11 s/step steady state after warm-up) |
| **Step 6 — classifier head + joint model** | ✅ `models/heads.py` (`ClassifierHead`) + `models/build.py` (`UNetWithClassifier`, `build_model`); single encoder pass via `forward_with_features`; **32,093,897 total params**; raw seg+class logits |
| **Step 7 — losses** | ✅ `engine/losses.py` — `DiceLoss`, `BCEDiceLoss` (BCEWithLogits on raw logits + Dice on sigmoid), `JointLoss` (seg + cls weighted); 3 new tests |
| **Step 8 — training engine** | ✅ `engine/train.py` — `Trainer`: device-aware AMP (XPU bf16 / CUDA fp16+GradScaler / CPU off), grad accumulation & clipping, schedulers, early stopping, best+latest checkpoints, history JSON, resume, test evaluation |
| **Step 9 — metrics + evaluate** | ✅ `engine/metrics.py` (per-image mIoU, mean Dice, top-1/top-5, macro P/R/F1, 200×200 confusion matrix, `compute_iou_single`) + `engine/evaluate.py` (`evaluate` returns metrics + loss + confusion matrix); 5 new tests |
| **Step 10 — training CLI** | ✅ `cli/train.py` — env/overrides, resume, smoke-batch limits; saves `history.json`, `test_metrics.json`, `confusion_matrix.npy`, `config.json`. Real XPU smoke train (2 epochs, limited batches) + resume to epoch 3 passed. `cli/infer.py` stays in Step 12 |
| **Step 11 — Attention U-Net** | ✅ `models/attention_unet.py`: `AttentionGate` (W_g/W_x/ReLU/psi→sigmoid), `AttentionUpBlock`, `AttentionUNet`, `AttentionUNetWithClassifier`; same classifier head; **32,619,509 params** (+525,612 vs base). XPU CLI smoke: 1 epoch, limited batches, train_loss 3.4030 / val_loss 4.2998 (smoke only). 3 new tests |
| **Step 12 — visualization + inference CLI** | ✅ `engine/visualize.py` adds `denormalize_image`, `plot_prediction_result`; `cli/infer.py` loads checkpoint, predicts any index/random N, saves required 3-panel figure with class names + IoU header. Verified on real val image with smoke Attention checkpoint (3 panels rendered correctly) |
| **Step 13 — reporting** | ✅ `engine/reporting.py` (load history/metrics, `build_comparison_table`, markdown table, `generate_run_report`, `generate_comparison_report`) + `visualize.py` `plot_training_curves`, `plot_confusion_matrix_heatmap`; `notebooks/04_results.ipynb` is an optional CLI-layout template, now marked superseded by the fully executed final notebook |
| **Step 14 — tests** | ✅ **45 tests pass** (`7 dataset + 8 transforms + 13 models + 3 losses + 5 metrics + 2 trainer + 4 visualize + 3 infer/reporting`), `ruff` clean |
| Full training runs & final numbers | ✅ **Done** on Arc B580: 50 epochs each. Base U-Net mIoU 0.7852 / top-1 40.37% / macro F1 39.03% (4.15 h, best epoch 48); Attention U-Net mIoU 0.8017 / top-1 45.01% / macro F1 43.88% (4.52 h, best epoch 49). Total **8.67 h**. Outputs under `notebooks/outputs/`. |
| **Step 15 — final ALL-IN-ONE notebook** (`notebooks/CSE428_Final_Project.ipynb`, untouched original) | ✅ **Executed end-to-end** on the B580: 48 cells (23 code + 25 markdown, inline, no `birdseg` imports); complete training outputs/metrics/figures embedded. |
| **Cell guide** (`notebooks/CSE428_Final_Project_CELL_GUIDE.md`) | ✅ 48 cell entries + detailed per-cell explanations; inline markdown before every code cell in the notebook |
| Bonus A / B / C | ✅ Implemented and run in the dedicated copy (`notebooks/CSE428_Final_Project_With_Bonus_Tasks/`): Bonus A 3 pretrained backbones, Bonus B optimizer×LR sweep, Bonus C BiFPN decoder. Main cells are unmodified in logic and load copied artifacts by default (`RETRAIN_MAIN_MODELS=False`); see the folder README/guide. Bonus C dead bottom-up branches fixed and freshly rerun by the user. |

> **All steps and bonus tasks are complete as implementation, and the main 50-epoch training runs are finished.** Both U-Net models, training/resume, evaluation, demo inference, reporting helpers, and the final self-contained notebook are built; tests 45 passed; final notebook executed end-to-end. The finalized bonus copy lives in its own folder with copied main outputs, new-image prediction, model reload, Base/Attention demos, worker-safe augmentation seeding, fixed BiFPN decoder, and RTX 4070 8 GB support.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [File Structure Reference](#2-file-structure-reference)
3. [Step 0 — Environment Setup](#step-0--environment-setup)
4. [Step 1 — Config & Environment Detection](#step-1--config--environment-detection)
5. [Step 2 — Dataset Loading & Mask Processing](#step-2--dataset-loading--mask-processing)
6. [Step 3 — EDA Notebook (Class Distribution + Mask Overlays)](#step-3--eda-notebook)
7. [Step 4 — Data Augmentation / Transforms](#step-4--data-augmentation--transforms)
8. [Step 5 — Base U-Net Model](#step-5--base-u-net-model)
9. [Step 6 — Classifier Head + Joint Model](#step-6--classifier-head--joint-model)
10. [Step 7 — Loss Functions](#step-7--loss-functions)
11. [Step 8 — Training Engine](#step-8--training-engine)
12. [Step 9 — Evaluation & Metrics](#step-9--evaluation--metrics)
13. [Step 10 — CLI Entry Points](#step-10--cli-entry-points)
14. [Step 11 — Attention U-Net Model](#step-11--attention-u-net-model)
15. [Step 12 — Visualization & Demo Inference](#step-12--visualization--demo-inference)
16. [Step 13 — Reporting (Curves, Confusion Matrix, Metrics Table)](#step-13--reporting)
17. [Step 14 — Tests](#step-14--tests)
18. [Step 15 — Final all-in-one notebook](#step-15--final-all-in-one-notebook)
19. [Bonus A — Backbone Comparison (MobileNet / EfficientNet / DenseNet)](#bonus-a--backbone-comparison)
20. [Bonus B — Hyperparameter Search](#bonus-b--hyperparameter-search)
21. [Bonus C — EfficientDet Decoder](#bonus-c--efficientdet-decoder)
22. [Appendix — Key Concepts Explained](#appendix--key-concepts-explained)

---

## 1. Project Overview

### What we're building

A **joint segmentation + classification** system for bird images:

```
Input Image (256×256×3)
        │
        ▼
┌─────────────────────┐
│   Encoder (shared)   │──→ Bottleneck Features ──→ Classifier Head ──→ 200-class logits
│                      │
│   Decoder (U-Net)    │──→ Segmentation Mask (256×256×1)
└─────────────────────┘
```

**Two models to build:**
1. **Base U-Net** — standard encoder-decoder with skip connections
2. **Attention U-Net** — same but with attention gates on skip connections

Both share the same classifier head attached to the encoder bottleneck.

### Dataset: CUB-200-2011

| Property | Value |
|----------|-------|
| Images | 11,788 |
| Classes | 200 bird species |
| Train/Test split | Provided in `train_test_split.txt` |
| Segmentation masks | Grayscale uint8 PNGs (threshold at 128 → binary) |
| Images per class | ~30–60 (relatively low → augmentation needed) |

### Marks breakdown

| Component | Weight |
|-----------|--------|
| Attendance | 1% |
| Presentation | 2% |
| Demonstration | 6% |
| Viva | 6% |

### Guidelines requirement → where it is delivered

| Requirement (from the PDF) | Delivered by | Step |
|---|---|---|
| Load data, observe class distribution | class-count bar chart in `notebooks/01_eda.ipynb` | 2, 3 |
| Threshold grayscale mask at 128 → binary | `mask = (mask >= 128)` in `CUBDataset` | 2 |
| 9 random indices → 3×3 image + mask overlay grid | `plot_mask_overlay_grid` called from EDA notebook | 3, 12 |
| Augment train set only, reasonable factor, keep validation set | `transforms.py`, stratified split manifest, `augmentation.*` in `base.yaml` | 2, 4 |
| Base U-Net architecture | `models/unet.py` | 5 |
| Classifier head attached to encoder output, trained together | `models/heads.py`, `JointLoss`, `Trainer` | 6, 7, 8 |
| Any image index → original class, predicted class, IoU, and 3 panels: `Original image` / `Image + True mask overlay` / `Image + Predict mask overlay` | `cli/infer.py` + `engine/visualize.py` | 10, 12 |
| Attention U-Net with the same classifier head, trained together, same presentation format | `models/attention_unet.py` | 11 |
| Training + validation loss curves inside the notebook | `notebooks/04_results.ipynb` | 8, 13 |
| mIoU for segmentation | `engine/metrics.py`, `engine/evaluate.py` | 9 |
| Top-1 & Top-5 accuracy, macro precision / recall / F1 | `engine/metrics.py` | 9 |
| Confusion-matrix heatmap | `engine/visualize.py` + results notebook | 9, 13 |
| Presentation, random-index demo, viva understanding | results notebook + Appendix + explanations in every step | 12, 13, Appendix |
| Bonus 1–3 (optional) | Bonus A / B / C below | Bonus A, B, C |

---

## 2. File Structure Reference

```
vision_project/                          ← D:\Projects All\CSE428\
├── configs/
│   ├── base.yaml                 ✅ DONE — hyperparameters
│   ├── env_local.yaml            ✅ DONE — local paths
│   ├── env_colab.yaml            ✅ DONE — Colab paths
│   └── env_kaggle.yaml           ✅ DONE — Kaggle paths
│
├── data/                         (gitignored content, .gitkeep placeholders)
│   ├── raw/                      ← Download CUB-200-2011 here
│   ├── interim/                  ← Generated manifests (CSV splits)
│   └── processed/                ← Resized/cached tensors (optional)
│
├── notebooks/
│   ├── 01_eda.ipynb              ✅ DONE — Step 3 (executed with outputs + figures)
│   ├── 02_train_colab.ipynb      ← Step 10 (Colab launcher)
│   ├── 03_train_kaggle.ipynb     ← Step 10 (Kaggle runner)
│   ├── 04_results.ipynb          ✅ created — Step 13 template (execute after full training)
│   ├── CSE428_Final_Project.ipynb          ✅ DONE — Step 15 self-contained upload & Run All notebook
│   └── CSE428_Final_Project_CELL_GUIDE.md  ✅ DONE — cell-by-cell explanation guide
│
├── src/
│   └── birdseg/                  ← Our installable package
│       ├── __init__.py           ✅ DONE (empty)
│       ├── env.py                ✅ DONE — Step 1 (+ seed_everything in Step 8)
│       ├── config.py             ✅ DONE — Step 1 (+ augmentation/training validation)
│       ├── data/
│       │   ├── __init__.py       ✅ DONE (package marker)
│       │   ├── manifest.py       ✅ DONE — Step 2 (metadata + stratified split manifest)
│       │   ├── dataset.py        ✅ DONE — Step 2 (CUBDataset + get_dataloaders)
│       │   └── transforms.py     ✅ DONE — Step 4 (Albumentations train/eval pipelines)
│       ├── models/
│       │   ├── __init__.py       ✅ DONE (package marker)
│       │   ├── unet.py           ✅ DONE — Step 5 (DoubleConv, DownBlock, UpBlock, UNet)
│       │   ├── attention_unet.py ✅ DONE — Step 11 (AttentionGate, AttentionUpBlock, AttentionUNet, AttentionUNetWithClassifier)
│       │   ├── heads.py          ✅ DONE — Step 6 (ClassifierHead)
│       │   └── build.py          ✅ DONE — Step 6 (UNetWithClassifier, build_model factory)
│       ├── engine/
│       │   ├── __init__.py       ✅ DONE (package marker)
│       │   ├── losses.py         ✅ DONE — Step 7 (DiceLoss, BCEDiceLoss, JointLoss)
│       │   ├── train.py          ✅ DONE — Step 8 (Trainer)
│       │   ├── evaluate.py       ✅ DONE — Step 9 (evaluate)
│       │   ├── metrics.py        ✅ DONE — Step 9 (Segmentation/ClassificationMetrics)
│       │   ├── reporting.py      ✅ DONE — Step 13 (curves/heatmaps/comparison table from run artifacts)
│       │   └── visualize.py      ✅ DONE — Step 3 EDA + Step 12/13 result visualization helpers
│       └── cli/
│           ├── __init__.py       ✅ DONE (package marker)
│           ├── train.py          ✅ DONE — Step 10 (training CLI)
│           └── infer.py          ✅ DONE — Step 12 (demo inference CLI)
│
├── scripts/
│   ├── setup_env.sh              ← Step 0
│   ├── setup_env.ps1             ← Step 0 (Windows)
│   └── sync_artifacts.sh         ← (optional, for cloud)
│
├── tests/
│   ├── conftest.py               ✅ DONE — Step 2 (synthetic mini-CUB fixture)
│   ├── test_dataset.py           ✅ DONE — Step 2 (7 dataset/manifest tests)
│   ├── test_transforms.py        ✅ DONE — Step 4 (8 transform/augmentation tests)
│   ├── test_models.py            ✅ DONE — Steps 5+6+11 (13 model tests incl. Attention)
│   ├── test_losses.py            ✅ DONE — Step 7 (3 tests)
│   ├── test_metrics.py           ✅ DONE — Step 9 (5 tests)
│   ├── test_trainer.py           ✅ DONE — Steps 8–10 (2 tests incl. resume/checkpoint/eval)
│   ├── test_visualize.py         ✅ DONE — Steps 12–13 (4 tests)
│   └── test_infer_reporting.py   ✅ DONE — Steps 12–14 (3 tests: infer helpers/reporting)
│
├── outputs/                      (gitignored)
│   ├── runs/                     ← Per-run logs
│   ├── checkpoints/              ← Saved models
│   └── exports/                  ← Final figures, tables
│
├── pyproject.toml                ✅ DONE
├── .gitignore                    ✅ DONE
├── README.md                     ✅ DONE
└── IMPLEMENTATION_PLAN.md        ← You are here
```

---

## Step 0 — Environment Setup

**Status: ✅ Complete (verified on local Intel Arc B580, Dec 30 2026).**

### What
Create an isolated virtual environment and install Python dependencies so everything else can run.

### Files to create
- `scripts/setup_env.ps1` — Windows local setup (this machine)
- `scripts/setup_env.sh` — Colab / Kaggle / Linux setup

### Hardware & compute matrix (three run targets)

| Where | GPU / backend | PyTorch install | `device` | AMP policy |
|-------|---------------|-----------------|----------|------------|
| **Local (Windows 11)** | **Intel Arc B580 (Battlemage, 12 GB)**, native **XPU** backend, no CUDA | Python 3.13 `.venv` + `torch`/`torchvision` XPU wheels from `https://download.pytorch.org/whl/xpu` | `"xpu"` (`device_index: 0`) | `bfloat16` autocast, **no GradScaler** |
| **Colab** | NVIDIA T4 / L4 / A100 (CUDA) | CUDA torch is preinstalled — **do not reinstall** | `"cuda"` | `float16` autocast + `GradScaler` |
| **Kaggle** | NVIDIA T4 / P100 (CUDA) | CUDA torch is preinstalled — **do not reinstall** | `"cuda"` | `float16` autocast + `GradScaler` |
| Any CPU-only machine | — | CPU wheel | `"cpu"` | AMP disabled |

### Intel Arc B580 — why this works (checked against PyTorch 2.16 docs, Dec 2026)

- PyTorch's **Intel GPU (XPU)** backend has been official since PyTorch 2.5 for Intel client GPUs on **both Linux and Windows**.
- **Intel Arc B-Series (Battlemage)** is on the validated-hardware list; supported OS is **Windows 11**.
- Only the **Intel GPU driver** is needed — runtime libraries ship inside the XPU wheels.
- XPU wheels are available for **Python 3.13 on Windows** (`torch 2.16.0+xpu` and matching `torchvision` on the XPU index).
- Training + inference, eager mode and `torch.compile` (Windows from PyTorch 2.7), FP32/FP16/BF16 and AMP are supported.
- We use **`bfloat16` autocast without GradScaler** on XPU (BF16 does not need loss scaling; avoids GradScaler FP64 requirements).
- Local `batch_size: 8` is a conservative default for 12 GB VRAM at 256×256; the standard `16` stays the default for Colab/Kaggle.

### The same code must run on all three — device-agnostic rules

1. **No `.cuda()` calls anywhere** — always `x = x.to(device)` and branch on `device.type` (`"xpu"`, `"cuda"`, `"cpu"`).
2. `env.py` gets two helpers (Step 1):
   - `resolve_device(name, index=0)` → `torch.device`; `"auto"` picks CUDA → XPU → CPU; an explicit `"xpu"` raises a clear message if `torch.xpu.is_available()` is false (driver problem).
   - `autocast_settings(device, amp, amp_dtype)` → returns `(enabled, dtype, use_scaler)` using the table above.
3. Trainer/engine:
   - `with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):` around forward + loss.
   - `GradScaler(device.type)` only when `use_scaler` is true (CUDA).
   - `pin_memory=(device.type == "cuda")`; `torch.xpu.synchronize()` when timing benchmarks on XPU.
   - `torch.load(..., map_location=device)` on every resume.
4. Windows DataLoader: start with `num_workers: 2` (`env_local.yaml`); drop to `0` if multiprocessing acts up.
5. Start with **eager mode** on all devices. `torch.compile` stays optional (works on XPU Windows ≥ 2.7), not required for correctness.
6. Checkpoints and metric code are **device-independent**: move tensors to CPU/NumPy before metrics.

### Windows 11 + Arc B580 setup (local)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu   # XPU wheels — required locally
python -m pip install -e ".[dev]"                                                         # editable project + dev tools
```
Or the script: `powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1`.
**Do not** run plain `pip install torch` on this machine — that gets the default wheel without Intel GPU support (and would overwrite the XPU build). If it happens, reinstall the XPU wheels.

### Colab / Kaggle setup
Torch is preinstalled there as CUDA — **do not reinstall it**.
```bash
git clone https://github.com/TamateNeko/CSE428-Bird-Segmentation-Classification.git
cd CSE428-Bird-Segmentation-Classification
bash scripts/setup_env.sh          # verifies accelerator + pip install -e ".[dev]"
```

### What the setup scripts will do
1. Verify the Python version is supported.
2. Local PowerShell script: create `.venv` with Python 3.13 if missing, then install **XPU torch/torchvision** first, then `pip install -e ".[dev]"`.
3. Cloud Bash script: keep the preinstalled CUDA torch, install `-e ".[dev]"`, warn if no accelerator is visible.
4. Print `torch.__version__`, `torchvision.__version__`, `torch.xpu.is_available()` / `torch.cuda.is_available()`, device name, and a `birdseg` import check.

### Why
- `pip install -e .` makes `birdseg` importable from anywhere (`from birdseg.data.dataset import ...`)
- `[dev]` adds pytest and ruff for testing/linting
- A `.venv` keeps project packages isolated and is already gitignored

### How to verify
```powershell
.\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('CUDA:', torch.cuda.is_available(), 'XPU:', torch.xpu.is_available()); print(torch.xpu.get_device_name(0)); print(torch.xpu.get_device_properties(0))"
.\.venv\Scripts\python.exe -c "import torch; x=torch.randn(1024,1024,device='xpu'); y=x@x; torch.xpu.synchronize(); print('xpu matmul OK', float(y.mean()))"
.\.venv\Scripts\python.exe -c "import birdseg; print('Package OK', birdseg.__file__)"
.\.venv\Scripts\python.exe -m pytest --version
```
Expected locally: torch 2.16.x+xpu imports, **`CUDA: False`, `XPU: True`**, device name contains `Arc(TM) B580`, package resolves to `src\birdseg\__init__.py`. If `XPU: False`, update the Intel Arc driver first; otherwise XPU training won't start.

### Dependencies explained

| Package | Why we need it |
|---------|---------------|
| `torch` + `torchvision` | Deep learning framework + pretrained backbones |
| `numpy` | Array operations, mask processing |
| `pandas` | Loading CSV metadata files from CUB dataset |
| `matplotlib` + `seaborn` | Plotting curves, confusion matrix heatmaps |
| `Pillow` | Loading/resizing images |
| `tqdm` | Progress bars during training |
| `scikit-learn` | Precision/recall/F1, confusion matrix, top-k accuracy |
| `albumentations` | Image augmentation library (alternative to manual transforms) |
| `opencv-python-headless` | Required by albumentations; headless avoids GUI library conflicts on servers |
| `pyyaml` | Loading our YAML config files |

---

## Step 1 — Config & Environment Detection

**Status: ✅ Complete.** Files: `src/birdseg/env.py`, `src/birdseg/config.py`. Verified with `ruff check`.

### What
Two files that let the rest of the code know *where things are* and *what settings to use*, regardless of whether you're on your laptop, Colab, or Kaggle.

### Files to create

#### `src/birdseg/env.py`
**Purpose:** Detect which environment we're running in and resolve all file paths.

**What it does:**
1. Checks for environment variables or known paths to decide: am I on local / Colab / Kaggle?
2. Loads the matching `env_*.yaml` file (paths, **device**, optional `overrides` for this machine)
3. Returns a dictionary of resolved absolute paths
4. Resolves the compute device and mixed-precision policy for **XPU (local Arc B580)**, **CUDA (Colab/Kaggle)**, or CPU

**Key logic:**
```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]   # repository root regardless of cwd

def detect_environment() -> str:
    # BIRDSEG_ENV override -> "/content" => colab -> "/kaggle" => kaggle -> local

def load_env_config(env_name=None, configs_dir=None) -> dict: ...
def resolve_paths(env_name=None, configs_dir=None) -> dict[str, Path]:
    # loads configs/env_{env_name}.yaml; relative local paths anchored at PROJECT_ROOT
    # returns {"data_root": ..., "outputs_dir": ..., "checkpoints_dir": ...}

def resolve_device(name: str = "auto", index: int = 0) -> torch.device:
    # "auto": cuda → xpu → cpu (verified: returns xpu:0 on the Arc B580)
    # explicit "xpu"/"cuda" checks availability and raises actionable RuntimeError if missing

def autocast_settings(device, amp: bool, amp_dtype: str = "auto"):
    # xpu  -> (True, torch.bfloat16, use_scaler=False)
    # cuda -> (True, torch.float16,  use_scaler=True)
    # cpu  -> (False, None, False)
    # explicit float16 -> GradScaler; explicit bfloat16 -> no scaler; aliases fp16/bf16 accepted
```

**Why separate from config.py?** Paths and the accelerator change per machine; hyperparameters don't. `env_local.yaml` sets `device: "xpu"`, `device_index: 0` and local `overrides.training` (`batch_size: 8`, `num_workers: 2`, `amp_dtype: "bfloat16"`); Colab/Kaggle keep `device: "cuda"`. `config.py` deep-merges `overrides` on top of `base.yaml` after loading `base.yaml`.

#### `src/birdseg/config.py`
**Purpose:** Load `configs/base.yaml` + optional CLI overrides into a typed Python dataclass.

**What it does:**
1. `load_config(base_path="configs/base.yaml", env=None, overrides=None)` — `env=None` auto-detects (local here)
2. Deep-merges the chosen `env_*.yaml` `overrides` section (local: batch 8, workers 2, bf16)
3. Applies optional overrides (dotted keys or nested mapping; unknown keys are rejected). Example:
   `load_config(env="local", overrides={"training.learning_rate": 0.0005, "training": {"num_epochs": 5}})`
4. Returns `Config` dataclasses: `dataset`, `model`, `augmentation`, `training`, `output`, plus `environment`, `device`, `device_index`, `paths` (absolute `Path`s).
5. Validates ranges/types while loading (image size 2 values, mask threshold 0–255, val split, mean/std 3 channels, batch/epochs ≥ 1, learning rate > 0, known amp dtype, known device).

**Why dataclasses?** Type hints + dot access (`config.training.batch_size`) instead of string keys (`config['training']['batch_size']`). Catches typos at write time.

### How to verify
```python
from birdseg.config import load_config
from birdseg.env import resolve_paths, resolve_device, autocast_settings

cfg = load_config("configs/base.yaml")   # auto-detects -> local
print(cfg.environment, cfg.device, cfg.device_index)  # local xpu 0
print(cfg.training.batch_size)                        # 8  (local override; base was 16)
print(cfg.training.amp_dtype)                         # bfloat16
print(cfg.model.features)                             # [64, 128, 256, 512]
print(cfg.paths.data_root)                            # D:\Projects All\CSE428\data\raw\CUB_200_2011

colab = load_config(env="colab")
print(colab.device, colab.training.batch_size, colab.training.num_workers)  # cuda 16 4
kaggle = load_config(env="kaggle")
print(kaggle.device, kaggle.training.batch_size)      # cuda 16

ov = load_config(env="local", overrides={"training.learning_rate": 0.0005})
print(ov.training.learning_rate, ov.training.batch_size)  # 0.0005 8

paths = resolve_paths("local")
print(paths["data_root"])            # D:\Projects All\CSE428\data\raw\CUB_200_2011
dev = resolve_device("xpu", 0)
print(dev, autocast_settings(dev, True, "auto"))  # xpu:0 (True, torch.bfloat16, False)
```
Run from the repo root with `.venv\Scripts\python.exe`, or run `ruff check src/birdseg/env.py src/birdseg/config.py`.

---

## Step 2 — Dataset Loading & Mask Processing

**Status: ✅ Complete.** Created `src/birdseg/data/manifest.py`, `src/birdseg/data/dataset.py`, `tests/conftest.py`, `tests/test_dataset.py`. 7 tests pass on a synthetic mini-CUB fixture.

### What
A PyTorch `Dataset` class that loads CUB images, their segmentation masks, and class labels.

### Files & roles

| File | Role |
|---|---|
| `src/birdseg/data/manifest.py` | Read CUB metadata, validate files, build/validate/load the stratified split CSV |
| `src/birdseg/data/dataset.py` | `CUBDataset` + `get_dataloaders(config, ...)` |
| `tests/conftest.py` | Synthetic 4-class × 10-image mini-CUB fixture (masks contain 127 / 128 / 255 to test the boundary) |
| `tests/test_dataset.py` | 7 tests: metadata, splits, corruption rejection, shapes/threshold, helpers, transforms, DataLoader batches |

### `manifest.py` — loading metadata and building splits

**`load_cub_metadata(root, validate_files=True)`** reads five official files:
`classes.txt`, `images.txt`, `image_class_labels.txt`, `train_test_split.txt`, `bounding_boxes.txt`.
It converts all ids to **0-based**, strips the numeric prefix from class names
(`"001.Black_footed_Albatross"` → `"Black_footed_Albatross"`), joins everything into one
DataFrame (`image_id, path, class_id, class_name, is_train, bbox_x, bbox_y, bbox_w, bbox_h`),
and checks: unique/contiguous ids, contiguous classes, folder-prefix ↔ label agreement,
positive boxes, no missing values; optionally verifies all image + mask files exist.

**`build_split_manifest(root, manifest_path=None, val_split=0.15, seed=42)`**
1. official test images (`is_train == 0`) → always `test` (never used for training or model selection)
2. for each class, shuffle only its **official-train** indices with `numpy.random.default_rng(seed)`
3. `n_val = max(1, round(n * val_split))` (capped at n−1) → every class has at least one train & one val image
4. writes **`data/interim/splits.csv`** atomically (columns `image_id, path, class_id, class_name, split`)
5. `validate_manifest` checks ids, labels, allowed split values, official-test isolation and per-class stratification
6. `ensure_split_manifest` reuses + validates an existing manifest, or builds it once if missing

The same manifest is reused by Base U-Net and Attention U-Net → fair comparison, no leakage.

### `CUBDataset(root, split, image_size=(256,256), mask_threshold=128, transform=None, manifest_path=None, ...)`

1. Resolves the root folder and loads/validates the split manifest (auto-builds if absent)
2. Filters the metadata to `train` / `val` / `test`; builds `classes` dict `{0: "Class_0", ...}`, `num_classes`
3. For a sample (`__getitem__`):
   - load image with PIL → RGB; load mask → grayscale (`L`)
   - resize both to `image_size`:
     - image: **bilinear**
     - mask: **nearest-neighbour** (no new intermediate values)
   - threshold mask: **`mask_np = (mask_uint8 >= mask_threshold).astype(float32)`** (threshold 128 by default)
   - optional `transform(image_np, mask_np)` hook (Step 4 will pass the augmentation/normalization pipeline here); the mask is re-binarized afterwards
   - convert to tensors: `image` → `(3, H, W)` float32; `mask` → `(1, H, W)` float32 binary
4. Returns a dict: `image`, `mask`, `label`, `class_name`, `image_id`, `image_path`, `mask_path`, `bbox` (x, y, w, h)

**Helpers:** `get_class_distribution()` → pandas Series with all classes (counts, zeros included);
`get_random_samples(n=9, seed=None)` → list of n dataset items.

### `get_dataloaders(config, train_transform=None, val_transform=None, test_transform=None, manifest_path=None, pin_memory=None)`
Returns `(train_loader, val_loader, test_loader)`. Uses `config.dataset.image_size/mask_threshold/val_split`,
`config.training.batch_size/num_workers/seed`; shuffles train only; `drop_last` on train when it has a full batch
(avoids BatchNorm on a 1-sample tail); `pin_memory` only for CUDA. Step 4 will supply transforms.

### What we verified
- synthetic 4-class × 10-image fixture: official split 32 train / 8 test; our val split = 1 per class (4 val), train 28
- `pytest tests/test_dataset.py -q` → **7 passed**
- mask values 127 → 0, 128 → 1, 255 → 1; masks contain only {0, 1}; images normalize to [0, 1]
- moving an official test image into train is rejected; same seed reproduces identical manifest
- image and mask transforms stay aligned; DataLoader batch shapes `(4,3,32,32)`, `(4,1,32,32)`, `(4,)`

### How to verify
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_dataset.py -q
.\.venv\Scripts\python.exe -m ruff check src/birdseg tests
```

### Real dataset — downloaded & verified (Dec 30 2026)

Location: **`data/raw/CUB_200_2011/`** (gitignored)

| Item | Value |
|---|---|
| Images | 11,788 `.jpg` (`images/001.Black_footed_Albatross/...`) |
| Segmentations | 11,788 `.png` (`segmentations/<same relative name>.png`) |
| Metadata | `classes.txt`, `images.txt`, `image_class_labels.txt`, `train_test_split.txt`, `bounding_boxes.txt` (also official `attributes/`, `parts/`, `README`) |
| Official split | 5,994 train / 5,794 test |
| Our manifest | **5,194 train / 800 val / 5,794 test** → `data/interim/splits.csv` (11,788 rows) |
| Per class | train 25–26, val exactly 4, test 11–30; all 200 classes present in train & val |

> Note: `val_split=0.15` with integer per-class `max(1, round(n*0.15))` gives 4 val images per class (800 total = 13.3% of the 5,994 official train) — balanced validation, official test untouched.

**How it was fetched**
- Dataset page: https://www.vision.caltech.edu/datasets/cub_200_2011/ (points to CaltechDATA records `20098` images, `20097` segmentations — current record ids/links redirect to `65de6-vp158` and `w9d68-gec53`).
- Official images archive (1,097.3 MiB): `https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1`; mirror used: `https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz` — **MD5 `97eceeb196236b17998738112f37df78` matches the official record**.
- Official segmentations archive (37.5 MiB): `https://data.caltech.edu/records/w9d68-gec53/files/segmentations.tgz?download=1` — **MD5 `4d47ba1228eae64f2fa547c47bc65255`**.
- Direct full-stream GETs stalled on this connection, so the archives were fetched with parallel HTTP Range requests (64 MB chunks images / 5 MB segmentations), merged, and MD5-verified. Both archives remain in `data/raw/_downloads/` (gitignored).
- Extraction: images archive → `data/raw` (creates `CUB_200_2011/` + `attributes.txt`); segmentations archive → `data/raw/CUB_200_2011/` (creates top-level `segmentations/`).
- `data/interim/splits.csv` generated once with `seed=42, val_split=0.15` (994 KB); reused and validated on every dataset creation.

**Real-data verification**
- `load_cub_metadata` → 11,788 rows, 200 classes, 5,994 official train / 5,794 official test.
- dataset lengths: train 5,194, val 800, test 5,794; first sample: image `(3,256,256)` float32 in [0.004, 0.992], mask `(1,256,256)` values `{0.0, 1.0}`, label 0, `Black_footed_Albatross`.
- 50 real test samples checked: shapes + binary mask OK.
- `get_dataloaders(local_config)` → lengths 649 / 100 / 725; first train batch: image `(8,3,256,256)`, mask `(8,1,256,256)`, label `(8,)`, pin_memory False; works with Windows `num_workers=2`.

---

## Step 3 — EDA Notebook

**Status: ✅ Complete.** Created & executed `notebooks/01_eda.ipynb` (14 cells with embedded outputs) and EDA helpers in `src/birdseg/engine/visualize.py`. Added notebook tooling to dev dependencies: `nbformat>=5.10`, `nbclient>=0.10`, `ipykernel>=6.29`. Registered the `birdseg` kernelspec in `.venv` and executed the notebook end-to-end via nbclient — no cell errors.

### What
A Jupyter notebook that explores the dataset visually. This satisfies the **"Dataset exploration and mask processing"** requirement.

### File to create
`notebooks/01_eda.ipynb`

### Notebook structure (14 cells)

1. **Title / markdown** — dataset link, purpose, saved figures location
2. **Imports** — `%matplotlib inline`, `load_config`, `CUBDataset`, visualize helpers
3. **Load dataset** — config auto-detect (local XPU) + `CUBDataset` for train/val/test; prints split summary table
4. **Class distribution** — bar chart of training counts per class; prints 200 classes, min 25 / max 26 / mean 25.97, `{25 images: 6 classes, 26 images: 194 classes}`
5. **Random 3×3 grid** — `np.random.default_rng(42).choice(len(train_ds), 9, replace=False)` gives dataset indices `[1046, 4014, 4456, 3395, 2277, 3621, 446, 2247, 462]`; calls `plot_mask_overlay_grid(...)` with **red semi-transparent mask overlay** and class-name titles
6. **Raw vs binary mask** — opens the raw uint8 PNG for the first sample: shape `(378, 500)`, dtype uint8, **6 grayscale levels** `[0, 51, 102, 153, 204, 255]`; prints raw fractions <128 / ≥128; checks dataset mask == nearest-resized raw mask `>= 128` → `True`; figure = original | raw grayscale mask | binary mask at 128
7. **Mask coverage** — over **all 5,194 training masks** after resize + threshold: mean `0.1319`, std `0.0781`, min `0.0101`, max `0.6702`, median `0.1157`, percentiles 5/25/50/75/95 = `[0.0408, 0.0773, 0.1157, 0.1676, 0.2712]` → small foreground (≈13% of pixels) motivates BCE + Dice
8. **Summary + saved-figure list**

### Reusable EDA helpers — `src/birdseg/engine/visualize.py`

| Function | Purpose |
|---|---|
| `mask_overlay(image, mask, alpha=0.45, color=(0.9,0.1,0.1))` | red semi-transparent blend where mask > 0.5 |
| `plot_mask_overlay_grid(samples, save_path=None, ...)` | **3×3 grid**, class-name titles, optional save — the required presentation format |
| `plot_class_distribution(distribution, save_path=None)` | per-class bar chart with mean line |
| `plot_mask_threshold_example(image, raw_mask, threshold=128)` | original image / raw grayscale / binary mask panels |
| `plot_mask_coverage_distribution(coverage, save_path=None)` | histogram of bird-pixel fraction with mean line |

All helpers convert tensors → numpy internally, return the matplotlib `Figure`, and only save when `save_path` is given (notebooks call `plt.show()`).

### Figures saved (gitignored, embedded in notebook outputs)

`outputs/exports/eda/class_distribution.png` · `mask_overlay_grid_3x3.png` · `mask_threshold_example.png` · `mask_coverage_distribution.png`

### How to verify
Open `notebooks/01_eda.ipynb` and run all cells (or view the saved embedded outputs). You should see:
- a bar chart with 200 bars (~25–26 training images each)
- the 3×3 grid of birds with red ground-truth mask overlays and class-name titles
- the raw 6-level grayscale mask next to the binary threshold-128 mask
- a histogram of mask coverage + mean/std/min/max/percentiles

Notebook tools are in the `dev` extra (`pip install -e ".[dev]"`); the executed notebook is saved with outputs.

---

## Step 4 — Data Augmentation / Transforms

**Status: ✅ Complete.** Created `src/birdseg/data/transforms.py`, extended `data/dataset.py` with `RepeatedDataset` + default transform wiring, added `tests/test_transforms.py`. Full test suite: **15 passed**; `ruff` clean.

### What
Train-only augmentation pipeline (Albumentations 2.0.8) that transforms image AND mask together so they stay aligned; deterministic ImageNet normalization for validation/test.

### Files changed / created
- `src/birdseg/data/transforms.py` — `TrainTransforms`, `EvalTransforms`, aliases `ValTransforms` / `TestTransforms`, `get_transforms(config, split, seed=None)`
- `src/birdseg/data/dataset.py` — added `RepeatedDataset`; `get_dataloaders` now builds default transforms if none are passed and wraps the train dataset with the augmentation factor
- `src/birdseg/config.py` — validates augmentation settings (factor ≥ 1, 0 < scale low ≤ high, non-negative limits, positive normalize std)
- `tests/test_transforms.py` — 8 new tests

### Why this matters
The guidelines say: *"The number of images per class is relatively low. So augment the images (only the train set) to improve model performance."*

### What it does

**`TrainTransforms(config, seed=None)`** — applied to numpy arrays BEFORE tensor conversion (the dataset then converts to CHW tensors):

| Transform | What it does | Why |
|-----------|-------------|-----|
| `A.HorizontalFlip(p=0.5)` | Mirror left↔right 50% chance (if `horizontal_flip: true`) | Birds face both directions |
| `A.VerticalFlip(p=0.5)` | off by default (`vertical_flip: false`) | — |
| `A.Affine(scale=(0.8,1.2), rotate=(-15,15), border_mode=cv2.BORDER_REFLECT_101, mask_interpolation=INTER_NEAREST, p=1.0)` | random scale + rotation | Birds perch at angles / varying sizes |
| `A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.8)` | random brightness/contrast | Lighting/camera varies |
| numpy Gaussian noise σ=0.01 (on [0,1] pixels), image only | after Albumentations, before normalization | regularisation |
| ImageNet normalization (mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`) | image only | match pretrained backbone statistics |

**Critical rule:** Every spatial transform (flip, rotate, scale) must be applied to BOTH the image and the mask with the SAME parameters. Color transforms (brightness, contrast, noise) only affect the image.
Albumentations' dual call `compose(image=image, mask=mask)` does this; mask always uses nearest-neighbour interpolation so it stays binary `{0,1}`.

**`EvalTransforms`** (aliases `ValTransforms` / `TestTransforms`):
Only ImageNet normalization; no random augmentation. Deterministic — same image gives exactly the same tensor every call.

**`get_transforms(config, split, seed=None)` factory:**
Returns `TrainTransforms` for `"train"` (optional seed for reproducibility/tests) or `EvalTransforms` for `"val"`/`"test"`. Accepts the full `Config` or just its `AugmentationConfig`.

**Augmentation factor — `RepeatedDataset` (`data/dataset.py`):**
`augmentation.factor: 3` wraps the train dataset in `RepeatedDataset(base, factor=3)`: length becomes `5194 × 3 = 15,582`; index `i` maps to `base[i % 5194]`. With `shuffle=True` + the stochastic train transform, each image is seen 3× per epoch with a **fresh random augmentation** each time. Validation/test are **never** repeated or augmented.

**`get_dataloaders(config, ...)` — now default-wired:**
If no explicit transforms are passed, it builds `get_transforms(config, split)` per split; wraps train in `RepeatedDataset` with the config factor; val/test use deterministic `EvalTransforms`; train DataLoader shuffles. Local config: batch 8, 2 workers, factor 3.

### How to verify
```python
from birdseg.config import load_config
from birdseg.data.transforms import get_transforms

cfg = load_config("configs/base.yaml")
aug = get_transforms(cfg, split="train")
img_aug, mask_aug = aug(original_img, original_mask)
assert img_aug.shape == original_img.shape          # same H,W,3 (normalized float32)
assert set(np.unique(mask_aug)).issubset({0.0, 1.0})  # mask still binary
```

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m ruff check src/birdseg tests
```

### Real-data verification results
- train transform stack: `HorizontalFlip → Affine → RandomBrightnessContrast` + Gaussian noise (σ 0.01) + normalize
- three augmentations of the same real training image gave different normalized tensors (ranges ~[-2.12, 2.64], finite)
- validation transform is deterministic; val masks unchanged
- `get_dataloaders(local_config)` → **train 1,947 batches**, val 100, test 725; train dataset length **15,582** (5,194 × 3), factor 3
- train batch: image `(8,3,256,256)`, mask `(8,1,256,256)`, labels `(8,)`, mask values `{0.0,1.0}`, finite normalized image
- 8 new tests cover: eval determinism, disabled augmentation, contract/randomness, flip alignment, geometric correlation, factory splits, `RepeatedDataset`, default loader wiring; total **15 passed**

---

## Step 5 — Base U-Net Model

**Status: ✅ Complete.** Created `src/birdseg/models/unet.py`, exported from `src/birdseg/models/__init__.py`, added `tests/test_models.py` (7 tests). Full suite: **22 passed**, `ruff` clean.

### What
The core segmentation architecture from the [U-Net paper](https://arxiv.org/abs/1505.04597).

### Files changed / created
- `src/birdseg/models/unet.py` — `DoubleConv`, `DownBlock`, `UpBlock`, `UNet`
- `src/birdseg/models/__init__.py` — exports the four classes
- `tests/test_models.py` — 7 tests (blocks, shapes, odd sizes, raw logits, feature consistency, gradients, bad features)

### Architecture diagram

```
Input (3×256×256)
    │
    ├─→ Enc1: DoubleConv(3→64)     ──skip──→ Dec1
    │       │
    │   MaxPool↓
    │       │
    ├─→ Enc2: DoubleConv(64→128)   ──skip──→ Dec2
    │       │
    │   MaxPool↓
    │       │
    ├─→ Enc3: DoubleConv(128→256)  ──skip──→ Dec3
    │       │
    │   MaxPool↓
    │       │
    ├─→ Enc4: DoubleConv(256→512)  ──skip──→ Dec4
    │       │
    │   MaxPool↓
    │       │
    └─→ Bottleneck: DoubleConv(512→1024)   (H/16)
            │
        Bilinear UpSample(2×) — channels stay 1024
            │
        Dec4: Cat(skip 512, up 1024)=1536 → DoubleConv(1536→512)
            │
        UpSample(2×) 512
            │
        Dec3: Cat(skip 256, up 512)=768 → DoubleConv(768→256)
            │
        UpSample(2×) 256
            │
        Dec2: Cat(skip 128, up 256)=384 → DoubleConv(384→128)
            │
        UpSample(2×) 128
            │
        Dec1: Cat(skip 64, up 128)=192 → DoubleConv(192→64)
            │
        Conv1×1(64→out_channels) → raw segmentation logits
            │
        Output logits (B,1,256,256); sigmoid is applied only for inference/metrics
```

### Building blocks explained

**`DoubleConv(in_channels, out_channels)`:**
```
Conv2d(3×3) → BatchNorm → ReLU → Conv2d(3×3) → BatchNorm → ReLU
```
Two convolutions in a row. This is the basic unit used everywhere in U-Net.

**`DownBlock(in_channels, out_channels)`:**
```
MaxPool(2×2) → DoubleConv(in_ch, out_ch)
```
Halves spatial dimensions and grows channels. Goes deeper into the image.

**`UpBlock(in_channels, skip_channels, out_channels, bilinear=True)`:**
```
Upsample(2×) → center-crop/pad to skip size → Concatenate(skip, up) → DoubleConv(conv_in, out_ch)
```
Doubles spatial dimensions. The skip connection from the encoder provides fine-grained spatial detail lost during downsampling. Default **bilinear** upsampling preserves channels (`conv_in = in_channels + skip_channels`); optional `bilinear=False` uses `ConvTranspose2d` which halves channels first. `_match_spatial` handles odd/non-divisible input sizes via centered crop/pad.

### UNet methods
- **`encode(x)`** → `(bottleneck, skips)` — encoder + bottleneck once
- **`decode(bottleneck, skips)`** → raw logits `(B, out_channels, H, W)`
- **`forward(x)`** → raw segmentation logits — **no sigmoid inside the model**
- **`get_encoder_features(x)`** → bottleneck after `adaptive_avg_pool2d(...,1).flatten(1)` → `(B, 1024)`; this feeds the future classifier head
- **`forward_with_features(x)`** → `(seg_logits, pooled_bottleneck_features)` from **one encoder pass** (used by the Step 6 joint model to avoid computing the encoder twice)

**Parameter count (default `features=[64,128,256,512]`, bilinear): 31,384,833 parameters (31.4M).**

### How to verify
```python
import torch
from birdseg.models.unet import UNet

model = UNet(in_channels=3, out_channels=1, features=[64,128,256,512]).eval()
x = torch.randn(2, 3, 256, 256)
with torch.no_grad():
    logits = model(x)
    logits2, feats = model.forward_with_features(x)
    pooled = model.get_encoder_features(x)
print(logits.shape)       # torch.Size([2, 1, 256, 256]) — raw logits, not [0,1]
print(feats.shape)        # torch.Size([2, 1024])
assert torch.allclose(logits, logits2) and torch.allclose(feats, pooled)
```

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q        # 22 passed (15 previous + 7 new)
.\.venv\Scripts\python.exe -m ruff check src/birdseg tests
```

### Real XPU verification (Intel Arc B580, bfloat16 autocast)
- default UNet: 31,384,833 params, all trainable
- forward + backward + Adam step successful at batch sizes 2, 4, 8 (256×256 input)
- batch 8: logits `(8,1,256,256)`, bottleneck features `(8,1024)`
- batch 8 peak memory: **2.25 GiB allocated / 2.39 GiB reserved** — fits the 12 GB B580 with local batch size 8
- timing: first step ~5–6 s (one-time kernel compilation/warm-up), then **~0.11 s per batch-8 fwd+bwd+Adam step** steady-state
- CPU tests also cover a non-divisible input (`50×70` → output preserved), raw-logit output (no `Sigmoid` module), and gradients reaching encoder, bottleneck and output conv

---

## Step 6 — Classifier Head + Joint Model

**Status: ✅ Complete.** Created `src/birdseg/models/heads.py` (`ClassifierHead`) and `src/birdseg/models/build.py` (`UNetWithClassifier`, `build_model`), updated `models/__init__.py`, added 3 tests to `tests/test_models.py`.

### What
Attach a classification branch to the U-Net encoder so we train segmentation AND classification simultaneously.

### Files to create

#### `src/birdseg/models/heads.py`
**`ClassifierHead(in_features, num_classes, dropout)`:**
```
Linear(1024→512) → BatchNorm → ReLU → Dropout(0.5)
Linear(512→256)  → BatchNorm → ReLU → Dropout(0.5)
Linear(256→200)  → raw logits (no softmax — CrossEntropyLoss does that internally)
```

#### `src/birdseg/models/build.py`
**Model factory function:**
```python
def build_model(config) -> nn.Module:
    if config.model.backbone == "unet":
        return UNetWithClassifier(...)
    elif config.model.backbone == "attention_unet":
        return AttentionUNetWithClassifier(...)
    # Bonus backbones added later
```

**`UNetWithClassifier`:**
Wraps `UNet` + `ClassifierHead`. Its `forward(x)` returns `(seg_logits, class_logits)` — **raw logits**, no sigmoid inside the model.

```python
def forward(self, x):
    seg_logits, bottleneck_feats = self.unet.forward_with_features(x)  # ONE encoder pass
    class_logits = self.classifier_head(bottleneck_feats)              # (B,200)
    return seg_logits, class_logits
```

**Actual implementation notes**
- `ClassifierHead(in_features=1024, num_classes=200, dropout=0.5)`: `Linear(1024→512) → BatchNorm1d → ReLU → Dropout → Linear(512→256) → BatchNorm1d → ReLU → Dropout → Linear(256→num_classes)` — raw logits.
- `UNetWithClassifier(in_channels=3, out_channels=1, num_classes=200, features=[64,128,256,512], classifier_dropout=0.5, bilinear=True)` uses `UNet.forward_with_features(x)` so the encoder runs **once** for both heads; returns `(seg_logits (B,1,H,W), class_logits (B,200))` raw logits. Also has `forward_segmentation(x)`.
- `build_model(config)` reads `config.model.backbone`: `"unet"` → `UNetWithClassifier`; `"attention_unet"` will dispatch to the Step 11 class; unknown → `ValueError`.
- Total parameters of the configured joint model: **32,093,897** (UNet 31,384,833 + classifier head 709,064).

**Why raw logits?** `BCEWithLogitsLoss` fuses sigmoid + BCE numerically safely, and PyTorch autocast (XPU bfloat16 / CUDA float16) forbids `BCELoss` after an explicit sigmoid. Metrics/inference apply `torch.sigmoid(seg_logits)` themselves.

### Why joint training?
- The encoder learns features useful for BOTH tasks
- Segmentation forces the encoder to understand WHERE the bird is
- Classification forces the encoder to understand WHAT the bird is
- Together they produce better features than either alone

### How to verify
```python
from birdseg.models.build import build_model
model = build_model(cfg)
seg, cls = model(torch.randn(2, 3, 256, 256))
print(seg.shape)  # (2, 1, 256, 256)
print(cls.shape)  # (2, 200)
```

---

## Step 7 — Loss Functions

**Status: ✅ Complete.** Created `src/birdseg/engine/losses.py`; added `tests/test_losses.py` (3 tests).

### What
The loss that combines segmentation error and classification error into one number for backpropagation.

### File to create
`src/birdseg/engine/losses.py`

### Three loss classes

**`DiceLoss`:**
Measures overlap between predicted and true mask.
```
Dice = 2 × |prediction ∩ ground_truth| / (|prediction| + |ground_truth|)
Loss = 1 - Dice
```
Range: 0 (perfect overlap) to 1 (no overlap). Better than BCE alone for imbalanced masks (bird is small relative to image).

**`BCEDiceLoss`:**
```
probs = sigmoid(seg_logits)
Loss  = 0.5 × BCEWithLogitsLoss(seg_logits, target) + 0.5 × DiceLoss(probs, target)
```
BCE handles per-pixel calibration; Dice handles region overlap. Together they work better than either alone. Using **logits + BCEWithLogitsLoss** is required for AMP-safe training on XPU/CUDA.

**`JointLoss`:**
```
Total = seg_weight × BCEDiceLoss(seg_logits, true_mask)
      + cls_weight × CrossEntropyLoss(class_logits, true_labels)
```
Default weights: `seg_weight=1.0`, `cls_weight=0.5`. Returns a dict `{"total", "seg", "cls"}` so we can log each component separately.

### How to verify
```python
from birdseg.engine.losses import JointLoss
loss_fn = JointLoss(seg_weight=1.0, cls_weight=0.5)
result = loss_fn(seg_logits, true_mask, class_logits, true_labels)
print(result['total'].item())  # Single scalar for .backward()
print(result['seg'].item())    # Segmentation component
print(result['cls'].item())    # Classification component
```

**Actual implementation notes**
- `DiceLoss(smooth=1.0)(probs, target)`: per-sample soft Dice on probabilities; returns `1 - mean(dice)`; perfect → 0; both empty → dice 1 → loss 0; shape mismatch → `ValueError`.
- `BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)(seg_logits, target)`: `0.5 × BCEWithLogitsLoss(logits, target) + 0.5 × DiceLoss(sigmoid(logits.float()), target)`. Verified equal to the manual formula and differentiable; safe under autocast.
- `JointLoss(seg_weight=1.0, cls_weight=0.5)`: returns `{'total', 'seg', 'cls'}` — `total` keeps the graph; `seg`/`cls` are detached for logging. `total = seg_weight × seg + cls_weight × CE(class_logits, labels)`.

---

## Step 8 — Training Engine

**Status: ✅ Complete.** Created `src/birdseg/engine/train.py` (`Trainer`), added `seed_everything()` to `env.py`, validated training hyperparameters in `config.py`, and added the Trainer/CLI integration test in `tests/test_trainer.py`.

### What
The main training loop that runs for N epochs, handles validation, checkpointing, and early stopping.

### File to create
`src/birdseg/engine/train.py`

### What happens each epoch

```
for epoch in range(num_epochs):
    ┌─── TRAIN PHASE ───┐
    │ model.train()      │
    │ for batch in train_loader:
    │   1. Move image, mask, label to device (xpu / cuda / cpu)
    │   2. Forward: seg_pred, cls_pred = model(image)
    │   3. Compute loss = JointLoss(seg_pred, mask, cls_pred, label)
    │   4. loss.backward()
    │   5. Clip gradients (prevent explosion)
    │   6. optimizer.step()
    │   7. Track metrics
    │
    ├─── VALIDATE PHASE ───┐
    │ model.eval()          │
    │ torch.no_grad()       │
    │ for batch in val_loader:
    │   1. Forward pass (no gradients)
    │   2. Compute loss + metrics
    │
    ├─── BOOKKEEPING ───┐
    │ 1. Step LR scheduler
    │ 2. Log metrics to JSON
    │ 3. Save checkpoint if best val_loss
    │ 4. Early stopping check
    └────────────────────┘
```

### Key features explained

**Gradient clipping (`clip_grad_norm_`):** Prevents gradients from exploding, which can happen with deep networks. Caps the total gradient norm at 1.0.

**Learning rate scheduler (Cosine Annealing):** Starts at `lr=0.001`, gradually decreases following a cosine curve to near-zero by the last epoch. Helps the model settle into a good minimum.

**Early stopping:** If validation loss doesn't improve for `patience=10` epochs, stop training. Prevents overfitting and saves time.

**Checkpointing:** Saves `best_model.pth` (lowest val loss) and `latest_model.pth` (most recent). Each checkpoint contains model weights, optimizer state, epoch number, and training history.

**Mixed precision (AMP) — device-aware:** wrap forward + loss in `torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp)`. Master weights stay fp32.
- **Local Intel Arc B580 (XPU):** `bfloat16` autocast, **no GradScaler**.
- **Colab/Kaggle (CUDA):** `float16` autocast + `GradScaler("cuda")`; unscale before clip/step.
- **CPU:** AMP disabled.
Settings come from `autocast_settings()` (Step 1). Also: `pin_memory` only for CUDA; seed CUDA/XPU appropriately (`torch.manual_seed` seeds all; add `torch.cuda.manual_seed_all` / `torch.xpu.manual_seed_all` if available); `torch.load(..., map_location=device)`; call `torch.xpu.synchronize()` before reading timers on XPU.

### How to verify
Run for 1–2 epochs on a small subset:
```python
# Temporarily set num_epochs=2, batch_size=4 in config
trainer = Trainer(model, train_loader, val_loader, cfg, device)
results = trainer.train()
print(results['best_val_loss'])
```

### Actual implementation notes
- `Trainer(model, train_loader, val_loader, config, device, run_name=None, verbose=True)` — `device` may be `torch.device` or config string (`"auto"|"xpu"|"cuda"|"cpu"`).
- AMP from `autocast_settings()`: **XPU bf16 no scaler**, **CUDA fp16 + `torch.amp.GradScaler`**, **CPU off**. Gradient accumulation divides each micro-batch loss by its actual group size (including the final shorter group); gradients are clipped to norm 1.0 before every optimizer step.
- Optimizers: `adam`, `adamw`, `sgd`; schedulers: `cosine`, `step`, `plateau`, `none`; `ReduceLROnPlateau` steps with validation loss.
- Saves best + latest checkpoints to `outputs/checkpoints/<run_name>/best_model.pth` and `latest_model.pth`; checkpoint includes model/optimizer/scheduler state, next epoch, best val loss/epoch, patience counter, histories and model info.
- `load_checkpoint(path)` restores everything and resumes at `next_epoch`; after `train()` finishes the best weights are loaded into the model.
- Writes `outputs/runs/<run_name>/history.json` (train + val metrics per epoch).
- `evaluate_test(test_loader)` calls `evaluate` with the configured JointLoss and returns all metrics + confusion matrix.
- `seed_everything(seed)` seeds Python, NumPy, PyTorch, CUDA and XPU.
- `run_name` defaults to `config.output.run_name` unless it is `"default"`, then to `config.model.backbone`.

### Real end-to-end verification (local Arc B580)
Command: `python -m birdseg.cli.train --env local --num-epochs 2 --max-train-batches 4 --max-val-batches 2 --max-test-batches 2 --run-name _smoke_step10`

- environment `local` → `xpu:0`; model `unet` **32,093,897 params**; **AMP=True dtype=torch.bfloat16**
- epoch 1: 18.5s, train_loss 3.4962, val_loss 3.4020, val_mIoU 0.1679, val_top5 0.1875 (best)
- epoch 2: 10.3s, train_loss 3.4472, val_loss 3.4367, lr 5e-4 (cosine)
- files produced: `outputs/runs/_smoke_step10/{history.json,test_metrics.json,confusion_matrix.npy,config.json}` and `outputs/checkpoints/_smoke_step10/{best_model.pth,latest_model.pth}`
- resume check: `--resume auto --num-epochs 3` loaded `latest_model.pth` (epoch 2) and trained epoch 3; history has 3 epochs
- these 2-epoch/limited-batch metrics are only a smoke test, **not** a final result. Smoke artifacts were deleted after verification.
- full suite: **35 passed** (includes 2 trainer tests covering 2 epochs + resume + checkpoint/eval consistency on the synthetic mini-CUB).

### XPU batch-size / VRAM benchmark — Attention U-Net on Arc B580 (Dec 30 2026)

Setup: real transformed CUB training batch (256×256), `AttentionUNetWithClassifier` (32.62M params), bf16 autocast, `JointLoss`, Adam; metrics are from the same batch repeated 4× after the first-step kernel warm-up.

| batch | peak allocated | peak reserved | steady step | img/s | observation |
|---:|---:|---:|---:|---:|---|
| 4 | 1.72 GiB | 1.95 GiB | 0.074 s | 54.3 | plenty free, slightly slower |
| 6 | 2.35 GiB | 2.56 GiB | 0.105 s | 57.0 | — |
| **8** | **2.99 GiB** | **3.35 GiB** | **0.134 s** | **59.6** | **current local default — best speed + lots of headroom** |
| 12 | 4.28 GiB | 4.63 GiB | 0.200 s | 60.0 | essentially tied; less headroom |
| 16 | 5.68 GiB | 6.36 GiB | 0.284 s | 56.4 | headroom remains, but slower per image |
| 24 | 8.56 GiB | 9.77 GiB | 0.460 s | 52.2 | only ~0.47 GiB free after — risky |
| 32 | 10.93 GiB | 12.41 GiB | 13.977 s | 2.3 | VRAM pressure/thrashing — **do not use** |

CPU DataLoader throughput (same transform pipeline, batch 8): workers=2 → 259 img/s, workers=4 → 639 img/s, workers=6 → 1100 img/s. GPU training is ~60 img/s, so **`num_workers: 2` is already sufficient**; more workers only add startup/RAM (CPU: Ryzen 5 7500F, 6C/12T, 15.6 GB RAM).

**Conclusion / decision:** keep local **batch_size: 8, num_workers: 2, bf16 AMP**. Larger physical batch uses the VRAM headroom but does not improve speed on this setup; it also reduces the number of optimizer steps per epoch and would require LR retuning to judge accuracy (test as a hyperparameter experiment / use gradient accumulation if a larger effective batch is desired). Cloud configs keep batch 16 as the standard CUDA setting (same model + AMP; GPU memory not yet benchmarked there).

---

## Step 9 — Evaluation & Metrics

**Status: ✅ Complete.** Created `src/birdseg/engine/metrics.py` (`SegmentationMetrics`, `ClassificationMetrics`, `compute_iou_single`) and `src/birdseg/engine/evaluate.py` (`evaluate`); added `tests/test_metrics.py` (5 tests).

### What
Compute all required metrics and generate the confusion matrix.

### Files to create

#### `src/birdseg/engine/metrics.py`

**`SegmentationMetrics`:**
Tracks across batches:
- **mIoU (mean Intersection over Union):** for each test image, compute `probs = sigmoid(seg_logits)`, threshold `probs > 0.5`, then `IoU = |pred ∩ true| / |pred ∪ true|`; mIoU is the mean over all test images. Primary segmentation metric required by the guidelines. (An empty ground-truth mask is counted as 1.0 only if the prediction is also empty; edge cases documented in code/tests.)
- **Mean Dice:** Alternative overlap metric.

**`ClassificationMetrics`:**
Tracks across batches:
- **Top-1 accuracy:** Fraction where predicted class = true class
- **Top-5 accuracy:** Fraction where true class is in the top 5 predicted probabilities
- **Macro precision:** Average precision across all 200 classes (each class weighted equally)
- **Macro recall:** Average recall across all 200 classes
- **Macro F1:** Harmonic mean of macro precision and recall
- **Confusion matrix:** 200×200 matrix of true vs predicted counts

#### `src/birdseg/engine/evaluate.py`
Function that runs the model on a DataLoader and returns all metrics + confusion matrix.

### How to verify
```python
from birdseg.engine.evaluate import evaluate
results = evaluate(model, test_loader, device, num_classes=200)
print(results['mIoU'])           # e.g. 0.72
print(results['top1_acc'])       # e.g. 0.45
print(results['top5_acc'])       # e.g. 0.78
print(results['macro_f1'])       # e.g. 0.43
print(results['confusion_matrix'].shape)  # (200, 200)
```

### Actual implementation notes
- `SegmentationMetrics(threshold=0.5)`: `update(seg_logits, target, from_logits=True)` uses `sigmoid(logits) > threshold`, per-image foreground IoU & Dice (float32); both-empty image → IoU 1.0; `compute() → {'mIoU', 'mean_Dice'}`.
- `ClassificationMetrics(num_classes=200, top_k=5)`: accumulates softmax probabilities; `compute() → {'top1_acc','top5_acc','macro_precision','macro_recall','macro_f1'}`; top-k = `min(top_k, num_classes)`; macro metrics use sklearn with `labels=range(num_classes)`, `average="macro"`, `zero_division=0`; `get_confusion_matrix()` → `(200,200)` int64 rows=true / cols=predicted.
- `compute_iou_single(pred_mask, true_mask, threshold=0.5)`: helper for the Step 12 demo; accepts probabilities or logits.
- `evaluate(model, data_loader, device, num_classes=200, loss_fn=None)` returns flat dict: required metrics + `loss`, `seg_loss`, `cls_loss` (if batches exist), `num_samples`, and `confusion_matrix` (numpy `(num_classes,num_classes)`). It restores the model's original train/eval mode.
- Verified tests cover perfect/empty/half masks, sigmoid threshold from logits, perfect classification, shifted top-5 case + confusion matrix, and `compute_iou_single`.

---

## Step 10 — CLI Entry Points

**Status: ✅ Training CLI complete.** Created `src/birdseg/cli/train.py`; tested with a real XPU smoke run and resume (details in Step 8). **`src/birdseg/cli/infer.py` is delivered in Step 12** (it needs the Step 12 prediction visualization).

### What
Command-line scripts so you can run training and inference without editing code.

### Files to create

#### `src/birdseg/cli/train.py`
```bash
python -m birdseg.cli.train --config configs/base.yaml --env local
python -m birdseg.cli.train --config configs/base.yaml --env colab --num_epochs 30
```
**What it does:**
1. Parse CLI args (config path, env name, any overrides)
2. Load config + resolve paths
3. Build model via `build_model(config)`
4. Build dataloaders via `get_dataloaders(config)`
5. Create Trainer and call `trainer.train()`
6. Run final evaluation on test set
7. Save metrics (`test_metrics.json`, `confusion_matrix.npy`, `config.json`) and history (`history.json`) — reporting figures are produced in Step 13

**Implemented CLI options (`python -m birdseg.cli.train`)**:
`--config` (default `configs/base.yaml`), `--env local|colab|kaggle` (default auto-detect), `--run-name`, `--num-epochs/--num_epochs`, `--batch-size`, `--learning-rate/--lr`, `--seed`, `--device auto|xpu|cuda|cpu`, `--device-index`, `--resume <path>|auto`, `--max-train-batches`, `--max-val-batches`, `--max-test-batches` (smoke), `--quiet`.

Outputs:
- `outputs/runs/<run_name>/history.json` (train + val per epoch)
- `outputs/runs/<run_name>/test_metrics.json`, `confusion_matrix.npy`, `config.json`
- `outputs/checkpoints/<run_name>/best_model.pth`, `latest_model.pth`

Example smoke command actually run on XPU:
```powershell
.\.venv\Scripts\python.exe -m birdseg.cli.train --env local --num-epochs 2 `
  --max-train-batches 4 --max-val-batches 2 --max-test-batches 2 --run-name _smoke_step10
```

#### `src/birdseg/cli/infer.py`
*(Implemented in Step 12 — placeholder specification below.)*
```bash
python -m birdseg.cli.infer --model base_unet --index 42
python -m birdseg.cli.infer --model attention_unet --random 9
```
**What it does:**
1. Load trained checkpoint
2. Load dataset
3. Run inference on specified index(es)
4. Display/save the 3-panel result figure

### How to verify
```bash
python -m birdseg.cli.train --config configs/base.yaml --env local --num_epochs 1
```

---

## Step 11 — Attention U-Net Model

**Status: ✅ Complete.** Created `src/birdseg/models/attention_unet.py`; `build_model` now dispatches `attention_unet`; exports updated; added 3 tests to `tests/test_models.py`; XPU smoke training passed.

### What
Upgrade the decoder to use **attention gates** on skip connections, per the [Attention U-Net paper](https://arxiv.org/abs/1804.03999).

### File to create
`src/birdseg/models/attention_unet.py`

### What's different from Base U-Net?

In Base U-Net, skip connections are concatenated directly:
```
decoder_input = concat(upsampled, skip_from_encoder)
```

In Attention U-Net, an **attention gate** filters the skip connection first:
```
attention_coeffs = AttentionGate(gate=decoder_feature, key=skip_from_encoder)
attended_skip = skip_from_encoder × attention_coeffs
decoder_input = concat(upsampled, attended_skip)
```

### AttentionGate explained

```
gate (from decoder)  ──→ 1×1 Conv ──→ ┐
                                        ├── Add ──→ ReLU ──→ 1×1 Conv ──→ Sigmoid ──→ α (0 to 1)
skip (from encoder)  ──→ 1×1 Conv ──→ ┘

output = skip × α
```

The gate learns a spatial attention map α where:
- α ≈ 1 → "this region is relevant, keep it"
- α ≈ 0 → "this region is irrelevant, suppress it"

This helps the model focus on the bird and ignore background clutter in the skip connections.

### `AttentionUNetWithClassifier`
Same pattern as `UNetWithClassifier` — wraps `AttentionUNet` + `ClassifierHead`.

**Rule from the guidelines:** keep the *previous* classifier head (same architecture/size) attached to the encoder output and train segmentation + classification jointly again. For a fair comparison we retrain with identical data splits, augmentation and loss weights; all reported metrics come from this second joint run.

### How to verify
```python
from birdseg.models.attention_unet import AttentionUNet
model = AttentionUNet(in_channels=3, out_channels=1)
out = model(torch.randn(2, 3, 256, 256))
print(out.shape)  # (2, 1, 256, 256)

# Compare parameter count with base U-Net
base = UNet(in_channels=3, out_channels=1)
print(f"Base U-Net: {sum(p.numel() for p in base.parameters()):,} params")
print(f"Attn U-Net: {sum(p.numel() for p in model.parameters()):,} params")
# Attention U-Net has slightly more params due to attention gates
```

### Actual implementation (Step 11 done)
- **`AttentionGate(gate_channels, skip_channels, inter_channels=out_channels//2)`**: 1×1 conv+BN for gate (`W_g`) and skip (`W_x`); gate upsampled to skip size if needed; `ReLU(W_g g + W_x x)` → 1×1 conv + BN + Sigmoid → `alpha`; returns `skip * alpha`.
- **`AttentionUpBlock(in_channels, skip_channels, out_channels, bilinear=True)`**: same upsample/concatenate/DoubleConv layout as Base `UpBlock`, but the skip is attention-filtered first. Uses `UpBlock._match_spatial` for odd sizes.
- **`AttentionUNet(UNet)`**: inherits the identical encoder, bottleneck, encoder-feature method and 1×1 output head; replaces the 4 decoder blocks with `AttentionUpBlock`s (one gate per skip level). Raw logits.
- **`AttentionUNetWithClassifier`**: wraps `AttentionUNet` + the same `ClassifierHead(1024→512→256→200)` architecture; single encoder pass via `forward_with_features`; signature `classifier_dropout` matches `UNetWithClassifier`.
- **`build_model`**: `"attention_unet"` → `AttentionUNetWithClassifier` (no longer raises NotImplemented).
- **Parameter count: 32,619,509** (vs 32,093,897 joint Base U-Net → +525,612 attention params).
- **Tests (3 new in `tests/test_models.py`)**: attention gate shape/range, AttentionUpBlock + AttentionUNet shapes & gates (small features), `AttentionUNetWithClassifier` factory + backprop through attention gates and classifier.
- **Real XPU smoke training (Arc B580)**:
  `.\.venv\Scripts\python.exe -m birdseg.cli.train --env local --backbone attention_unet --run-name _smoke_attention --num-epochs 1 --max-train-batches 4 --max-val-batches 2 --max-test-batches 2`
  → model 32,619,509 params, `xpu:0`, bf16 AMP; epoch 1 20.4s, train_loss 3.4030, val_loss 4.2998. Smoke only (limited batches) — not final metrics; artifacts deleted after verification.

---

## Step 12 — Visualization & Demo Inference

**Status: ✅ Complete.** Added `denormalize_image` + `plot_prediction_result` to `engine/visualize.py`; created `src/birdseg/cli/infer.py`; verified on the real validation image with the smoke Attention checkpoint; 4 visualization tests + 3 infer/reporting tests added.

### What
Functions to produce the exact visual formats required by the guidelines.

### File to create
`src/birdseg/engine/visualize.py`

Inference first computes `probs = torch.sigmoid(seg_logits)`; overlay uses `probs > 0.5`.

### Two key visualization functions

**`plot_mask_overlay_grid(samples, save_path)`:**
- 3×3 grid of images with red mask overlays
- Each subplot titled with class name
- Matches the format in the guidelines PDF (page 1)

**`plot_prediction_result(image, true_mask, pred_mask, orig_class, pred_class, iou, save_path)`:**
- 3 panels side by side:
  1. Original image
  2. Image + true mask overlay (red)
  3. Image + predicted mask overlay (red)
- Header text: `Original class - "X" / Predicted class - "Y" / IoU - Z%`
- Matches the format in the guidelines PDF (page 2)

### How the overlay works
```python
overlay = image.copy()
overlay[mask > 0.5, 0] = min(overlay[..., 0] + 0.4, 1.0)  # Boost red
overlay[mask > 0.5, 1] *= 0.6  # Reduce green
overlay[mask > 0.5, 2] *= 0.6  # Reduce blue
```
This creates a red-tinted overlay on the bird region.

### Actual implementation (Step 12 done)
- **`plot_prediction_result(image, true_mask, pred_mask, orig_class, pred_class, iou, save_path=None)`** creates 3 side-by-side panels titled exactly `Original image`, `Image + True mask overlay`, `Image + Predict mask overlay`, with suptitle:
  `Original class - "..."` / `Predicted class - "..."` / `IoU - XX.X%`. Accepts CHW tensor or HWC numpy in [0,1]; saves PNG at 150 dpi if `save_path` given; returns Figure.
- **`denormalize_image(image, mean, std)`** reverses ImageNet normalization for display.
- **`cli/infer.py`** (headless Agg backend):
  - args: `--config`, `--env`, `--model {unet,base_unet,attention_unet}`, `--checkpoint PATH`, `--split {train,val,test}`, `--index N` **or** `--random N`, `--seed`, `--device`, `--output-dir`.
  - loads checkpoint metadata (`model_info`) to rebuild `UNetWithClassifier` or `AttentionUNetWithClassifier`, loads weights, runs eval on XPU/CUDA/CPU with bf16/fp16 autocast when enabled.
  - uses deterministic `EvalTransforms` (no random augmentation); computes probabilities = `sigmoid(seg_logits)`; IoU via `compute_iou_single`; predicts class via `argmax(class_logits)`.
  - prints `Original class`, `Predicted class`, `IoU`, and saves `outputs/exports/demo/<model>_<split>_<index>.png`.
  - `--random N` prints a mean-IoU + accuracy summary across the sampled indices.
- **Verified**: smoke attention checkpoint + real val image index 0 →
  Original class `"Black footed Albatross"`, Predicted class `"Red headed Woodpecker"`, IoU `11.7%` (untrained 1-epoch smoke model — check of format only) → 3-panel PNG rendered correctly. Output located at `outputs/_smoke_demo/attention_unet_val_00000.png` during verification; deleted afterwards.

---

## Step 13 — Reporting

**Status: ✅ Helpers + results notebook template complete.** Added `src/birdseg/engine/reporting.py`, `plot_training_curves`, `plot_confusion_matrix_heatmap`, and `notebooks/04_results.ipynb`. **Actual final figures/numbers are pending full training runs** (only limited-batch smoke runs were executed).

### What
Generate all required plots and metric tables for the presentation.

### Where
`notebooks/04_results.ipynb` (trained-model curves, metric tables, demo figures). Figures go to `outputs/exports/` or per-run `outputs/runs/<run>/figures/`.

### Required outputs

| Output | Source | Format |
|--------|--------|--------|
| Training + validation loss curves | `train_history.json` | Line plot (4 subplots: total, seg, cls, mIoU) |
| mIoU for segmentation | Test evaluation | Single number + curve |
| Top-1 accuracy | Test evaluation | Single number |
| Top-5 accuracy | Test evaluation | Single number |
| Macro precision | Test evaluation | Single number |
| Macro recall | Test evaluation | Single number |
| Macro F1 | Test evaluation | Single number |
| Confusion matrix heatmap | Test evaluation | 200×200 seaborn heatmap |

### Comparison table (Base U-Net vs Attention U-Net)

| Metric | Base U-Net | Attention U-Net |
|--------|-----------|-----------------|
| mIoU | ? | ? |
| Top-1 Acc | ? | ? |
| Top-5 Acc | ? | ? |
| Macro P | ? | ? |
| Macro R | ? | ? |
| Macro F1 | ? | ? |

### Actual implementation (Step 13 done)
- **`engine/reporting.py`**
  - `load_history(run_dir)` → `history.json` dictionary; `load_test_metrics(run_dir)` → flat test metrics.
  - `build_comparison_table(metrics_by_model)` → pandas DataFrame (rows: mIoU, Top-1 Acc, Top-5 Acc, Macro P, Macro R, Macro F1; columns: model names).
  - `comparison_table_markdown(table)` → markdown table string.
  - `generate_run_report(run_dir, out_dir=None, model_name=None)` → loads history + metrics, saves `training_curves.png` and (if `confusion_matrix.npy` exists) `confusion_matrix_heatmap.png`; returns figure paths and metrics.
  - `generate_comparison_report(run_dirs, out_dir)` → per-run reports + `comparison_table.csv` + `comparison_table.md`, returns table and paths.
- **`engine/visualize.py`** additions:
  - `plot_training_curves(train_history, val_history, save_path, model_name)` → 4 subplots: total loss, seg loss, cls loss, mIoU, each with train + val curves.
  - `plot_confusion_matrix_heatmap(cm, class_names, save_path, title, normalize=True)` → seaborn row-normalized heatmap; 200×200; returns Figure.
- **`notebooks/04_results.ipynb`** (8 cells, kernelspec `birdseg`) — ready-to-run after both full training runs:
  - loads `outputs/runs/unet/` and `outputs/runs/attention_unet/`, raises a clear error if artifacts are missing
  - calls `generate_comparison_report` → displays the comparison markdown/table, training curves, confusion heatmaps, detailed test metric table, and any demo figures
  - expected output directory: `outputs/exports/final_report/`
  - **not executed yet** because full models are not trained. After training run the notebook (or use its functions) to fill the final results.

---

## Step 14 — Tests

**Status: ✅ Complete.** Full suite covers dataset, transforms, Base & Attention U-Net, losses, metrics, trainer/resume, visualization, inference helpers and reporting. **45 tests pass**, `ruff` clean.

### What
Minimal tests to catch bugs early.

### Files to create

#### `tests/test_dataset.py`
- Test that `CUBDataset` returns correct tensor shapes
- Test that masks are binary (only 0 and 1)
- Test that class labels are in range [0, 199]
- Test that train/val/test splits don't overlap

#### `tests/test_models.py`
- Test that UNet output shape matches input spatial dims
- Test that output is raw logits with the right shape; `torch.sigmoid(out)` is in [0, 1]
- Test that `get_encoder_features` returns correct shape
- Test that `UNetWithClassifier` returns both seg mask and logits
- Same tests for AttentionUNet

#### `tests/test_losses.py`
- Test that DiceLoss is 0 when pred == target
- Test that JointLoss returns dict with 'total', 'seg', 'cls'
- Test that loss is differentiable (`.backward()` doesn't crash)

### How to run
```bash
pytest tests/ -v
```

### Actual test suite (45 tests)

| File | Tests | Covers |
|---|---|---|
| `tests/test_dataset.py` | 7 | metadata, split manifest (stratified, deterministic, rejects test leakage), sample shapes/threshold, class distribution, transform hook, DataLoader batches |
| `tests/test_transforms.py` | 8 | eval determinism, disabled augmentation, transform contract/randomness, flip alignment, geometric correlation, factory, `RepeatedDataset`, default loader wiring |
| `tests/test_models.py` | 13 | DoubleConv/Down/Up shapes, odd sizes, raw logits, encoder features, gradients, `ClassifierHead`, `UNetWithClassifier`, `build_model`, AttentionGate/AttentionUpBlock/AttentionUNet/AttentionUNetWithClassifier |
| `tests/test_losses.py` | 3 | Dice perfect/half/empty, BCEDice formula + differentiability, JointLoss components + backprop |
| `tests/test_metrics.py` | 5 | Seg perfect/empty/half masks, sigmoid-from-logits, classification perfect, top-5 + shifted confusion matrix, IoU single helper |
| `tests/test_trainer.py` | 2 | 2 epochs on mini-CUB with grad accumulation, checkpoints/history/evaluate/resume consistency, best-weight restore, empty val loader rejection |
| `tests/test_visualize.py` | 4 | denormalize, prediction 3-panel titles/header, 4 training-curve subplots, confusion heatmap |
| `tests/test_infer_reporting.py` | 3 | `_predict_one` output + saved PNG, checkpoint → unet/attention model rebuild, reporting figures + comparison table |

All tests use the synthetic 4-class mini-CUB fixture on CPU (fast, no network/GPU dependency); real-data/XPU verification was run manually for Steps 2–12.

---

## Step 15 — Final all-in-one notebook

**Status: ✅ Complete & smoke-verified.** Built `notebooks/CSE428_Final_Project.ipynb` (48 cells: 23 code + 25 markdown) + companion `notebooks/CSE428_Final_Project_CELL_GUIDE.md` (48 cells explained). Executed end-to-end via nbclient on the local B580 with `CSE428_SMOKE=1`: **22.8 s, 0 errors**. Final clean copy has no outputs and defaults to the full 50-epoch runs; full training results are still pending.

### Goal
Deliver **one notebook file, `notebooks/CSE428_Final_Project.ipynb`**, that you can upload to **Google Colab or Kaggle**, click **Run All**, and get the whole project shown in that notebook: setup → imports → data → EDA → augmentation → Base U-Net → results → Attention U-Net → results → comparison → demo → conclusion. It is the presentation/demo artifact; the modular `src/birdseg` package remains the development/test source of truth.

### How it will be self-contained
- **All code is inline in the notebook** (no `from birdseg...` imports required, so uploading only the `.ipynb` is enough).
- **First cell = setup**: install missing packages (do NOT reinstall the preinstalled CUDA torch on Colab/Kaggle), detect GPU (`cuda`), seed, set constants.
- **Dataset cell**: if `CUB_200_2011` is not present, download/extract it (same official/mirror URLs + MD5 checks from Step 2) or use a mounted Drive/Kaggle Input path; then build/load the split manifest.
- Works on Colab/Kaggle CUDA and CPU fallback; no local Windows/XPU paths needed (the local XPU path stays in the modular package/tests).
- Sections are executed top-to-bottom with outputs saved in the notebook so the submitted copy already displays every figure/metric.

### Planned notebook sections
1. **Setup & imports** — pip installs, GPU detection, seed, config
2. **Dataset & manifest** — download check, split counts, class distribution (EDA bar chart)
3. **EDA / mask processing** — 9 random indices → 3×3 red mask-overlay grid; raw grayscale mask vs binary at threshold 128; mask coverage statistics
4. **Augmentation** — train-only synchronized image+mask transforms (factor 3), before/after visual examples
5. **Base U-Net + classifier head** — model definition with explanation, JointLoss (BCEWithLogits + Dice + CrossEntropy), training loop, train/val loss curves
6. **Base U-Net results** — test mIoU, top-1, top-5, macro precision/recall/F1, confusion matrix heatmap, prediction examples
7. **Attention U-Net** — attention gate explanation + model, same data/split/config, train together again, loss curves + same metrics + confusion matrix
8. **Comparison** — Base U-Net vs Attention U-Net metric table/chart
9. **Demo** — pick/random image index → model → required 3-panel output: `Original class - "..." / Predicted class - "..." / IoU - XX%`, `Original image` | `Image + True mask overlay` | `Image + Predict mask overlay`
10. **Conclusion & saved outputs** — summary, figures, optional bonus results

### Actual implementation (Steps 15 done)
- **Files**: `notebooks/CSE428_Final_Project.ipynb` (94 KB, 48 cells) and `notebooks/CSE428_Final_Project_CELL_GUIDE.md` (36 KB, cell map + detailed explanation of all 48 cells).
- **Self-contained**: all 23 code cells are inline — no `birdseg` imports. It imports only standard/third-party libraries; first cell checks/installs missing non-torch packages; second sets device/config; third auto-detects or downloads/extracts CUB-200-2011 (MD5-verified chunked download); fourth builds the stratified manifest. All later code is inline.
- **Every code cell is preceded by a markdown cell explaining what happens.**
- **Cell map**:
  - 1–2: setup / imports / device / config / seed
  - 3–4: dataset acquisition / metadata + stratified manifest
  - 5–6: train/eval transforms / CUBDataset + repeated dataset + DataLoaders
  - 7–10: class distribution / required 3×3 overlay grid / raw-vs-binary mask proof / coverage statistics
  - 11: augmentation preview
  - 12–14: Base U-Net blocks / classifier head + joint model / Attention U-Net + same head + factory
  - 15–16: losses / metrics + evaluate
  - 17–19: training engine / train Base U-Net / train Attention U-Net
  - 20–21: train+val loss curves / test metrics + Base-vs-Attention table + confusion-matrix heatmaps
  - 22: required 3-panel demo for 3 random test indices
  - 23: summary + artifact list
- **Run modes**: default = full (50 epochs each, augmentation factor 3, batch 16 CUDA / 8 XPU / 4 CPU); `CSE428_SMOKE=1` = quick check (1 epoch, 2 train batches, 1 val/test batch, batch 4, factor 1). Optional env: `CSE428_DATA_ROOT`, `CSE428_OUTPUT_DIR`.
- **Timers**: training cells 18/19 wrap `run_training` in `try/finally` and print wall-clock training time for Base U-Net and Attention U-Net (even if interrupted); test evaluation is timed separately. Times are stored in `*_history.json` (`train_time_sec`) and `results_summary.json` (`training_times_seconds`, `total_training_time_seconds`, `evaluation_times_seconds`); cell 23 prints the total training time. The modular `Trainer.train()` also returns `train_time_sec` / prints total time, and `cli/train.py` prints and saves total training + evaluation wall times.
- **Dataset search fix**: cell 3 searches `CSE428_DATA_ROOT`, current dir and up to 3 parent directories (so opening the notebook from `notebooks/` still finds `../data/raw/CUB_200_2011`), plus Colab/Kaggle locations; if none found it downloads/extracts. Verified fixed search from `cwd=notebooks`.
- **Smoke verification details**: nbclient with kernel `birdseg`, env `CSE428_SMOKE=1`, temp output dir; 48 cells / 23 code / **0 errors**, 22.8 s on B580 XPU. Verified generated artifacts: `class_distribution.png`, `mask_overlay_grid_3x3.png`, `mask_threshold_example.png`, `mask_coverage_distribution.png`, `augmentation_preview.png`, both training-curve PNGs, both confusion-heatmap PNGs, 3 demo PNGs, both best checkpoints, histories, test metrics, comparison CSV, `results_summary.json`. The demo figure showed the exact required header (`Original class`, `Predicted class`, `IoU`) + 3 panels. Final notebook file remains clean (0 outputs) and temp smoke outputs were deleted.
- **Note**: `CSE428_SMOKE=1` results are for pipeline checking only — not final metrics. Full training has not been run yet; once executed, the notebook's saved outputs/figures/table become the final results. Best checkpoints are saved per run; auto-resume after disconnect is not built into the notebook (run on a GPU runtime that allows enough time, or save outputs to Drive).

### Practical compute notes
- Training both joint models is heavy (two full runs). The notebook uses the `CSE428_SMOKE=1` env switch for a fast check and saves best checkpoints/histories, but it does not auto-resume an interrupted run; for a full run choose a GPU runtime with enough time and optionally redirect `CSE428_OUTPUT_DIR` to Google Drive.
- The repository copy was clean; the user's local run has since saved some cell outputs. After you execute the full run on Colab/Kaggle (or locally), save the executed copy so all figures/metrics are embedded for submission/demo.

### Completion checks
- Upload to Colab/Kaggle and Run All (or local nbclient execution) with no cell errors.
- Every PDF requirement appears inside that one notebook: 3×3 grid, threshold proof, augmentation proof, Base U-Net + classifier joint training, Attention U-Net + same classifier joint training, loss curves, mIoU, top-1/top-5, macro P/R/F1, confusion heatmap, required demo format.
- A top "How to run" markdown cell explains runtime setup and expected duration.

---

## Bonus A — Backbone Comparison

> **Implemented status:** Delivered in `notebooks/CSE428_Final_Project_With_Bonus_Tasks/CSE428_Final_Project - With Bonus Tasks.ipynb` (Bonus A cells), not as a `birdseg` module. The as-built experiment freezes each ImageNet-pretrained torchvision classifier (MobileNetV2, EfficientNet-B0, DenseNet-121), extracts penultimate features for the fixed CUB train/val/test splits, and trains a 200-way linear probe (12 epochs). This is a **transfer/linear-probe comparison** — not a like-for-like replacement of the U-Net encoder. Earlier manual-run test top-1: MobileNetV2 64.8%, EfficientNet-B0 74.7%, DenseNet-121 65.3%; main Attention U-Net 45.0%. Results CSV/PNG are written to `outputs/bonus/` on Run All.

### What
Replace the U-Net encoder with pretrained MobileNetV2, EfficientNet-B0, or DenseNet-121 and compare.

### File to create
`src/birdseg/models/backbones.py`

### Approach
Use `torchvision.models` to get pretrained backbones, extract intermediate feature maps at multiple scales, and feed them into the same U-Net decoder.

### Comparison table to produce

| Backbone | Params | mIoU | Top-1 | Top-5 | F1 |
|----------|--------|------|-------|-------|-----|
| Base U-Net | ~31M | ? | ? | ? | ? |
| MobileNetV2 | ~3.4M | ? | ? | ? | ? |
| EfficientNet-B0 | ~5.3M | ? | ? | ? | ? |
| DenseNet-121 | ~8M | ? | ? | ? | ? |

---

## Bonus B — Hyperparameter Search

> **Implemented status:** Delivered in the dedicated bonus notebook. It sweeps **Adam / AdamW / SGD × 6 learning rates** by training only a **linear classifier head** on frozen EfficientNet-B0 (best Bonus A backbone) features — it does **not** tune the U-Net. Best earlier validation top-1: Adam, lr≈0.005 (≈76.0% test top-1). Full sweep CSV + heatmap are written to `outputs/bonus/` on Run All.

### What
Systematically test different learning rates, optimizers, and other hyperparameters.

### Approach
Grid search or manual sweeps:
- Learning rates: [0.01, 0.005, 0.001, 0.0005, 0.0001]
- Optimizers: [Adam, AdamW, SGD]
- Batch sizes: [8, 16, 32]

Record results in a table and plot.

---

## Bonus C — EfficientDet Decoder

> **Implemented status:** Delivered in the dedicated bonus notebook. Replaces the U-Net decoder with two **BiFPN** blocks (weighted top-down + bottom-up fusion, depthwise-separable convs) on the exact Base U-Net encoder, then warm-starts encoder/classifier/out_conv from `unet_best.pt` and jointly fine-tunes for **3 epochs** at lr 3e-4. Final BiFPN block uses only the top-down path so there are no dead bottom-up parameters (27,284,965 params total; all parameters receive gradients). This is a budget-limited architectural demo, **not** a 50-epoch from-scratch comparison. Outputs go to `outputs/bonus/` and `outputs/checkpoints/bifpn_unet_best.pt` on Run All.

### What
Replace the U-Net decoder with BiFPN (Bidirectional Feature Pyramid Network) from [EfficientDet](https://arxiv.org/abs/1911.09070).

### Difficulty: High
This requires implementing weighted bidirectional feature fusion — significantly more complex than the standard U-Net decoder.

---

## Appendix — Key Concepts Explained

### What is U-Net?
A neural network shaped like a "U". The left side (encoder) compresses the image into abstract features. The right side (decoder) expands those features back to full resolution. Skip connections bridge corresponding levels, preserving spatial detail.

### What is a segmentation mask?
A per-pixel label map. For binary segmentation: 1 = bird, 0 = background. The model predicts this mask, and we compare it to the ground truth mask using IoU.

### What is IoU (Intersection over Union)?
```
IoU = |predicted ∩ ground_truth| / |predicted ∪ ground_truth|
```
- IoU = 1.0 → perfect prediction
- IoU = 0.0 → no overlap
- mIoU = mean IoU across all test samples

### What is joint training?
Training one model to do two tasks simultaneously. The shared encoder learns features useful for both segmentation and classification. The total loss is a weighted sum of both task losses.

### What is an attention gate?
A small neural network that produces a spatial map (same size as the feature map) with values between 0 and 1. It acts as a soft mask, telling the decoder "focus here, ignore there." Applied to skip connections so the decoder gets filtered, relevant features from the encoder.

### What is mixed precision training?
Using lower-precision floats for most computations while keeping fp32 master weights. Two formats: **float16** (needs loss scaling via GradScaler) and **bfloat16** (same exponent range as fp32, no loss scaling). Local Intel Arc B580 (XPU) uses bfloat16 autocast; Colab/Kaggle CUDA uses float16 + GradScaler.

### What are XPU, CUDA and MPS? (device backends)
- **XPU** — PyTorch's backend for Intel GPUs (Arc B580 locally). Device string `"xpu"`; check with `torch.xpu.is_available()`.
- **CUDA** — NVIDIA GPU backend on Colab/Kaggle. Device string `"cuda"`.
- **MPS** — Apple Silicon (not used here).
Our code moves tensors with `.to(device)` and chooses AMP from `device.type`, so the same training code runs on all targets.

### What is early stopping?
Monitoring validation loss during training. If it stops improving for N epochs, we stop training and use the best checkpoint. This prevents overfitting (memorizing training data instead of learning general patterns).

### What is a confusion matrix?
A 200×200 table where row i, column j = "how many times did the model predict class j when the true class was i?" Diagonal = correct predictions. Off-diagonal = confusions. Useful for seeing which bird species the model confuses with each other.

---

## Execution Order Summary

```
Step 0  → Setup environment
Step 1  → Config + env detection
Step 2  → Dataset loading
Step 3  → EDA notebook (uses Steps 1-2)
Step 4  → Augmentation transforms
Step 5  → Base U-Net model
Step 6  → Classifier head + joint model (uses Step 5)
Step 7  → Loss functions
Step 8  → Training engine (uses Steps 2, 4, 6, 7)
Step 9  → Evaluation + metrics
Step 10 → CLI entry points (uses Steps 8, 9)
Step 11 → Attention U-Net (uses Step 6 pattern)
Step 12 → Visualization + demo
Step 13 → Reporting (uses Steps 8, 9, 12)
Step 14 → Tests (can be done alongside any step)
Bonus A → After Steps 5-10 are working
Bonus B → After Steps 5-10 are working
Bonus C → After Steps 5-10 are working
```

Each step builds on the previous ones. Don't skip ahead — verify each step works before moving on.
