# CSE428 Implementation Plan — Step by Step

> **How to use this document:** Each step is self-contained. Complete one step, verify it works, then move to the next. Every step tells you *what file(s) to create*, *what it does*, *why*, and *how to test it*.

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
18. [Bonus A — Backbone Comparison (MobileNet / EfficientNet / DenseNet)](#bonus-a--backbone-comparison)
19. [Bonus B — Hyperparameter Search](#bonus-b--hyperparameter-search)
20. [Bonus C — EfficientDet Decoder](#bonus-c--efficientdet-decoder)
21. [Appendix — Key Concepts Explained](#appendix--key-concepts-explained)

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
│   ├── 01_eda.ipynb              ← Step 3
│   ├── 02_train_colab.ipynb      ← Step 10 (Colab launcher)
│   └── 03_train_kaggle.ipynb     ← Step 10 (Kaggle runner)
│
├── src/
│   └── birdseg/                  ← Our installable package
│       ├── __init__.py           ✅ DONE (empty)
│       ├── env.py                ← Step 1
│       ├── config.py             ← Step 1
│       ├── data/
│       │   ├── dataset.py        ← Step 2
│       │   └── transforms.py     ← Step 4
│       ├── models/
│       │   ├── unet.py           ← Step 5
│       │   ├── attention_unet.py ← Step 11
│       │   ├── heads.py          ← Step 6
│       │   └── build.py          ← Step 6 (factory)
│       ├── engine/
│       │   ├── losses.py         ← Step 7
│       │   ├── train.py          ← Step 8
│       │   ├── evaluate.py       ← Step 9
│       │   └── metrics.py        ← Step 9
│       └── cli/
│           ├── train.py          ← Step 10
│           └── infer.py          ← Step 12
│
├── scripts/
│   ├── setup_env.sh              ← Step 0
│   └── sync_artifacts.sh         ← (optional, for cloud)
│
├── tests/
│   ├── test_dataset.py           ← Step 14
│   ├── test_models.py            ← Step 14
│   └── test_losses.py            ← Step 14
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

### What
Install Python dependencies so everything else can run.

### Files to create
- `scripts/setup_env.sh` (or `setup_env.ps1` for Windows)

### What goes in it
```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install project in editable mode
pip install -e ".[dev]"
```

### Why
- `pip install -e .` makes `birdseg` importable from anywhere (`from birdseg.data.dataset import ...`)
- `[dev]` adds pytest and ruff for testing/linting

### How to verify
```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "import birdseg; print('Package OK')"
```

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
| `opencv-python` | Required by albumentations |
| `pyyaml` | Loading our YAML config files |

---

## Step 1 — Config & Environment Detection

### What
Two files that let the rest of the code know *where things are* and *what settings to use*, regardless of whether you're on your laptop, Colab, or Kaggle.

### Files to create

#### `src/birdseg/env.py`
**Purpose:** Detect which environment we're running in and resolve all file paths.

**What it does:**
1. Checks for environment variables or known paths to decide: am I on local / Colab / Kaggle?
2. Loads the matching `env_*.yaml` file
3. Returns a dictionary of resolved absolute paths

**Key logic:**
```python
def detect_environment() -> str:
    if os.path.exists("/content"):       return "colab"
    if os.path.exists("/kaggle"):        return "kaggle"
    return "local"

def resolve_paths(env_name: str) -> dict:
    # Load configs/env_{env_name}.yaml
    # Return {"data_root": ..., "outputs_dir": ..., "checkpoints_dir": ...}
```

**Why separate from config.py?** Paths change per machine; hyperparameters don't. Keeping them separate means you can share `base.yaml` across environments without editing it.

#### `src/birdseg/config.py`
**Purpose:** Load `configs/base.yaml` + optional CLI overrides into a typed Python dataclass.

**What it does:**
1. Reads `configs/base.yaml`
2. Merges any CLI overrides (e.g., `--learning_rate 0.0005`)
3. Returns a `Config` dataclass with nested sections: `config.dataset`, `config.model`, `config.training`, etc.

**Why dataclasses?** Type hints + dot access (`config.training.batch_size`) instead of string keys (`config['training']['batch_size']`). Catches typos at write time.

### How to verify
```python
from birdseg.config import load_config
from birdseg.env import resolve_paths

cfg = load_config("configs/base.yaml")
print(cfg.training.batch_size)       # 16
print(cfg.model.features)            # [64, 128, 256, 512]

paths = resolve_paths("local")
print(paths["data_root"])            # ./data/raw/CUB_200_2011
```

---

## Step 2 — Dataset Loading & Mask Processing

### What
A PyTorch `Dataset` class that loads CUB images, their segmentation masks, and class labels.

### File to create
`src/birdseg/data/dataset.py`

### What it does — line by line explanation

**`__init__`:**
1. Read `classes.txt` → build `{0: "Black_footed_Albatross", 1: "Laysan_Albatross", ...}` mapping
2. Read `images.txt` → get `{image_id: "001.Black_footed_Albatross/image_0001.jpg"}` mapping
3. Read `train_test_split.txt` → know which images are train (1) vs test (0)
4. Read `bounding_boxes.txt` → bounding box per image (useful later)
5. Filter to the requested split (`train`, `val`, or `test`)
   - The CUB dataset gives us train/test. We further split train into train/val (85%/15%)

**`__getitem__(idx)`:**
1. Look up the image path → load with PIL → convert to RGB
2. Look up the mask path → load with PIL → convert to grayscale (L mode)
3. Resize both to `config.dataset.image_size` (256×256)
   - Image: bilinear interpolation (smooth)
   - Mask: nearest-neighbor (preserves sharp edges, no blending)
4. **Threshold the mask:** `mask = (mask >= 128).astype(float32)` — this converts the multi-level certainty mask into a clean binary mask
5. Convert to PyTorch tensors: image → `(3, H, W)`, mask → `(1, H, W)`
6. Return a dict: `{"image": tensor, "mask": tensor, "label": int, "class_name": str}`

**Helper methods:**
- `get_class_distribution()` → pandas Series of counts per class (for EDA)
- `get_random_samples(n=9)` → list of n random samples (for visualization)

### Also create: `get_dataloaders(config)` function
Returns three `DataLoader` objects: `train_loader`, `val_loader`, `test_loader` with proper batching, shuffling (train only), and num_workers.

### How to verify
```python
from birdseg.data.dataset import CUBDataset
ds = CUBDataset(root="data/raw/CUB_200_2011", split="train")
sample = ds[0]
print(sample['image'].shape)    # torch.Size([3, 256, 256])
print(sample['mask'].shape)     # torch.Size([1, 256, 256])
print(sample['mask'].unique())  # tensor([0., 1.])  ← binary!
print(sample['class_name'])     # e.g. "Black_footed_Albatross"
print(len(ds))                  # ~5000+
```

---

## Step 3 — EDA Notebook

### What
A Jupyter notebook that explores the dataset visually. This satisfies the **"Dataset exploration and mask processing"** requirement.

### File to create
`notebooks/01_eda.ipynb`

### Cells in order

**Cell 1 — Imports & Config**
```python
from birdseg.config import load_config
from birdseg.env import resolve_paths
from birdseg.data.dataset import CUBDataset
```

**Cell 2 — Load dataset**
```python
cfg = load_config("configs/base.yaml")
paths = resolve_paths("local")
train_ds = CUBDataset(paths["data_root"], split="train", ...)
```

**Cell 3 — Class distribution bar chart**
- Plot a bar chart: x-axis = class index (0–199), y-axis = number of images
- Shows that each class has ~30–60 images (low → need augmentation)

**Cell 4 — Random 3×3 grid with mask overlays**
- Pick 9 random indices
- For each: show the image with a red semi-transparent overlay where mask=1
- Title each subplot with the class name
- **This matches the exact format shown in the guidelines PDF**

**Cell 5 — Mask statistics**
- Histogram of mask coverage (what fraction of each image is bird?)
- Print mean/std/min/max

### How to verify
Run all cells. You should see:
- A bar chart with 200 bars
- A 3×3 grid of bird images with red overlays
- A histogram of mask coverage

---

## Step 4 — Data Augmentation / Transforms

### What
Augmentation pipeline that transforms image AND mask together (so they stay aligned).

### File to create
`src/birdseg/data/transforms.py`

### Why this matters
The guidelines say: *"The number of images per class is relatively low. So augment the images (only the train set) to improve model performance."*

### What it does

**`TrainTransforms` class:**
Applied to numpy arrays BEFORE tensor conversion (so image and mask transform together):

| Transform | What it does | Why |
|-----------|-------------|-----|
| Horizontal flip | Mirror left↔right (50% chance) | Birds face both directions |
| Random rotation | ±15° | Birds perch at angles |
| Random brightness | ±20% | Lighting varies |
| Random contrast | ±20% | Camera settings vary |
| Gaussian noise | σ=0.01 | Prevents overfitting |

**Critical rule:** Every spatial transform (flip, rotate, scale) must be applied to BOTH the image and the mask with the SAME parameters. Color transforms (brightness, contrast, noise) only affect the image.

**`ValTransforms` / `TestTransforms`:**
Only normalization (ImageNet mean/std). No random augmentation.

**`get_transforms(config, split)` factory:**
Returns the right transform pipeline based on split name.

### How to verify
```python
from birdseg.data.transforms import get_transforms
aug = get_transforms(cfg, split="train")
img_aug, mask_aug = aug(original_img, original_mask)
# Check shapes match, mask is still binary
assert img_aug.shape == original_img.shape
assert set(np.unique(mask_aug)).issubset({0.0, 1.0})
```

---

## Step 5 — Base U-Net Model

### What
The core segmentation architecture from the [U-Net paper](https://arxiv.org/abs/1505.04597).

### File to create
`src/birdseg/models/unet.py`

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
    └─→ Bottleneck: DoubleConv(512→1024)
            │
        UpSample↑
            │
        Dec4: Cat(skip4, up) → DoubleConv(1024→512)
            │
        UpSample↑
            │
        Dec3: Cat(skip3, up) → DoubleConv(512→256)
            │
        UpSample↑
            │
        Dec2: Cat(skip2, up) → DoubleConv(256→128)
            │
        UpSample↑
            │
        Dec1: Cat(skip1, up) → DoubleConv(128→64)
            │
        Conv1×1(64→1) + Sigmoid
            │
        Output mask (1×256×256)
```

### Building blocks explained

**`DoubleConv(in_ch, out_ch)`:**
```
Conv2d(3×3) → BatchNorm → ReLU → Conv2d(3×3) → BatchNorm → ReLU
```
Two convolutions in a row. This is the basic unit used everywhere in U-Net.

**`DownBlock(in_ch, out_ch)`:**
```
MaxPool(2×2) → DoubleConv(in_ch, out_ch)
```
Halves spatial dimensions, doubles channels. Goes deeper into the image.

**`UpBlock(in_ch, out_ch)`:**
```
Upsample(2×) → Concatenate(skip_connection) → DoubleConv(in_ch, out_ch)
```
Doubles spatial dimensions, halves channels. The skip connection from the encoder provides fine-grained spatial detail that was lost during downsampling.

### Key method: `get_encoder_features(x)`
Runs only the encoder path and returns the bottleneck features after global average pooling → a fixed-size vector `(B, 1024)`. This is what the classifier head will use.

### How to verify
```python
import torch
from birdseg.models.unet import UNet
model = UNet(in_channels=3, out_channels=1, features=[64,128,256,512])
x = torch.randn(2, 3, 256, 256)
out = model(x)
print(out.shape)          # torch.Size([2, 1, 256, 256])
print(out.min(), out.max())  # Between 0 and 1 (sigmoid)

feats = model.get_encoder_features(x)
print(feats.shape)        # torch.Size([2, 1024])
```

---

## Step 6 — Classifier Head + Joint Model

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
Wraps `UNet` + `ClassifierHead`. Its `forward(x)` returns `(seg_mask, class_logits)`.

```python
def forward(self, x):
    seg_mask = self.unet(x)                        # (B,1,H,W)
    bottleneck_feats = self.unet.get_encoder_features(x)  # (B,1024)
    class_logits = self.classifier_head(bottleneck_feats) # (B,200)
    return seg_mask, class_logits
```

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
Loss = 0.5 × BCE(pred, target) + 0.5 × DiceLoss(pred, target)
```
BCE handles per-pixel calibration; Dice handles region overlap. Together they work better than either alone.

**`JointLoss`:**
```
Total = seg_weight × BCEDiceLoss(pred_mask, true_mask)
      + cls_weight × CrossEntropyLoss(pred_logits, true_labels)
```
Default weights: `seg_weight=1.0`, `cls_weight=0.5`. Returns a dict `{"total", "seg", "cls"}` so we can log each component separately.

### How to verify
```python
from birdseg.engine.losses import JointLoss
loss_fn = JointLoss(seg_weight=1.0, cls_weight=0.5)
result = loss_fn(pred_mask, true_mask, pred_logits, true_labels)
print(result['total'].item())  # Single scalar for .backward()
print(result['seg'].item())    # Segmentation component
print(result['cls'].item())    # Classification component
```

---

## Step 8 — Training Engine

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
    │   1. Move image, mask, label to GPU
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

**Mixed precision (AMP):** Uses float16 for forward/backward passes where safe, float32 for master weights. ~2× speedup on modern GPUs with negligible accuracy loss.

### How to verify
Run for 1–2 epochs on a small subset:
```python
# Temporarily set num_epochs=2, batch_size=4 in config
trainer = Trainer(model, train_loader, val_loader, cfg, device)
results = trainer.train()
print(results['best_val_loss'])
```

---

## Step 9 — Evaluation & Metrics

### What
Compute all required metrics and generate the confusion matrix.

### Files to create

#### `src/birdseg/engine/metrics.py`

**`SegmentationMetrics`:**
Tracks across batches:
- **mIoU (mean Intersection over Union):** `|pred ∩ true| / |pred ∪ true|` averaged over all samples. The primary segmentation metric required by the guidelines.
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

---

## Step 10 — CLI Entry Points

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
7. Save all figures and metrics

#### `src/birdseg/cli/infer.py`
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

---

## Step 12 — Visualization & Demo Inference

### What
Functions to produce the exact visual formats required by the guidelines.

### File to create
`src/birdseg/engine/visualize.py` (or put in a `utils/` module)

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

---

## Step 13 — Reporting

### What
Generate all required plots and metric tables for the presentation.

### Where
Can be a notebook section or a standalone script. Figures go to `outputs/exports/`.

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

---

## Step 14 — Tests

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
- Test that output values are in [0, 1] (sigmoid)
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

---

## Bonus A — Backbone Comparison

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
Using 16-bit floats (float16) instead of 32-bit (float32) for most computations. Modern GPUs have special hardware for float16 that's ~2× faster. We keep a float32 copy of the weights for numerical stability.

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
