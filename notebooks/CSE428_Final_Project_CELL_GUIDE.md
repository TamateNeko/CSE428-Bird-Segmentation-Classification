# CSE428 Final Project Notebook — Cell-by-Cell Guide

This markdown file explains **every cell** of `notebooks/CSE428_Final_Project.ipynb`. Every code cell in the notebook is also immediately preceded by its own inline markdown explanation cell. The notebook is self-contained (no `birdseg` imports): upload just the `.ipynb` to Colab/Kaggle, choose a GPU runtime and Run All.

## Quick run settings

- **Default full run**: 50 epochs for Base U-Net + 50 epochs for Attention U-Net, augmentation factor 3, batch 16 on CUDA / 8 on Intel XPU / 4 on CPU. Expect several hours; save outputs/checkpoints to Drive if available.
- **Fast smoke check**: set environment `CSE428_SMOKE=1` before starting the kernel → 1 epoch, 2 train batches, 1 val/test batch, batch 4, augmentation factor 1. Useful to verify the whole pipeline in minutes; metrics are not final.
- **Optional env vars**: `CSE428_DATA_ROOT` (path to existing CUB-200_2011 folder), `CSE428_OUTPUT_DIR` (where figures/checkpoints/histories are written, default `./outputs`).
- **Dataset** auto-detection checks common local/Colab/Kaggle paths, otherwise downloads the MD5-verified archives using parallel HTTP Range chunks and extracts them.
- **Metrics shown**: mIoU + mean Dice (segmentation), top-1/top-5 accuracy, macro precision/recall/F1, 200×200 confusion-matrix heatmap, train/val loss curves, Base vs Attention comparison table, 3-panel demo.

## Cell map (all cells in order)

| Notebook cell | Type | Section |
|---:|---|---|
| 1 | Markdown | CSE428 Fall 2026 — Bird Segmentation & Classification (CUB-200-2011) |
| 2 | Markdown | Cell 1 — Environment check & install missing packages |
| 3 | Code | Cell 1 — Environment check & install missing packages |
| 4 | Markdown | Cell 2 — Imports, device detection, global configuration, seed |
| 5 | Code | Cell 2 — Imports, device detection, global configuration, seed |
| 6 | Markdown | Cell 3 — Locate or download + extract CUB-200-2011 |
| 7 | Code | Cell 3 — Locate or download + extract CUB-200-2011 |
| 8 | Markdown | Cell 4 — Metadata validation & stratified train/val/test manifest |
| 9 | Code | Cell 4 — Metadata validation & stratified train/val/test manifest |
| 10 | Markdown | Cell 5 — Synchronized train augmentation & deterministic eval transforms |
| 11 | Code | Cell 5 — Synchronized train augmentation & deterministic eval transforms |
| 12 | Markdown | Cell 6 — CUBDataset, repeated training dataset, DataLoaders |
| 13 | Code | Cell 6 — CUBDataset, repeated training dataset, DataLoaders |
| 14 | Markdown | Cell 7 — Dataset EDA: split summary & class distribution |
| 15 | Code | Cell 7 — Dataset EDA: split summary & class distribution |
| 16 | Markdown | Cell 8 — Required 3×3 grid: 9 random indices with red mask overlays |
| 17 | Code | Cell 8 — Required 3×3 grid: 9 random indices with red mask overlays |
| 18 | Markdown | Cell 9 — Mask processing proof: raw uint8 certainty mask → binary at threshold 128 |
| 19 | Code | Cell 9 — Mask processing proof: raw uint8 certainty mask → binary at threshold 128 |
| 20 | Markdown | Cell 10 — Mask coverage statistics |
| 21 | Code | Cell 10 — Mask coverage statistics |
| 22 | Markdown | Cell 11 — Augmentation preview (train only, image + mask stay aligned) |
| 23 | Code | Cell 11 — Augmentation preview (train only, image + mask stay aligned) |
| 24 | Markdown | Cell 12 — Base U-Net architecture (double conv, down, up, U-Net) |
| 25 | Code | Cell 12 — Base U-Net architecture (double conv, down, up, U-Net) |
| 26 | Markdown | Cell 13 — Classifier head and joint Base U-Net model |
| 27 | Code | Cell 13 — Classifier head and joint Base U-Net model |
| 28 | Markdown | Cell 14 — Attention gate, Attention U-Net, same classifier head, model factory |
| 29 | Code | Cell 14 — Attention gate, Attention U-Net, same classifier head, model factory |
| 30 | Markdown | Cell 15 — Joint loss: Dice + BCE-with-logits + CrossEntropy |
| 31 | Code | Cell 15 — Joint loss: Dice + BCE-with-logits + CrossEntropy |
| 32 | Markdown | Cell 16 — Required metrics + evaluation function |
| 33 | Code | Cell 16 — Required metrics + evaluation function |
| 34 | Markdown | Cell 17 — Training engine: AMP, scheduler, early stopping, checkpointing, evaluation |
| 35 | Code | Cell 17 — Training engine: AMP, scheduler, early stopping, checkpointing, evaluation |
| 36 | Markdown | Cell 18 — Train Base U-Net + classifier head jointly |
| 37 | Code | Cell 18 — Train Base U-Net + classifier head jointly |
| 38 | Markdown | Cell 19 — Train Attention U-Net + the same classifier head jointly |
| 39 | Code | Cell 19 — Train Attention U-Net + the same classifier head jointly |
| 40 | Markdown | Cell 20 — Required training + validation loss curves |
| 41 | Code | Cell 20 — Required training + validation loss curves |
| 42 | Markdown | Cell 21 — Required test metrics, Base vs Attention comparison & confusion-matrix heatmaps |
| 43 | Code | Cell 21 — Required test metrics, Base vs Attention comparison & confusion-matrix heatmaps |
| 44 | Markdown | Cell 22 — Required demo: any/random image index → class prediction + mask overlays |
| 45 | Code | Cell 22 — Required demo: any/random image index → class prediction + mask overlays |
| 46 | Markdown | Cell 23 — Save final summary artifacts & list outputs |
| 47 | Code | Cell 23 — Save final summary artifacts & list outputs |
| 48 | Markdown | Conclusion — what to look for in this notebook |

## Detailed explanation of every cell

### Cell 1 — Markdown — CSE428 Fall 2026 — Bird Segmentation & Classification (CUB-200-2011)

**One self-contained notebook.** Everything is inline: setup, dataset download/checks, EDA, mask processing, augmentation, Base U-Net + classifier head, Attention U-Net + the same classifier head, all required metrics/curves/heatmaps, and demo inference.

**How to run**
1. Upload this single `.ipynb` to **Google Colab** or **Kaggle** and choose a **GPU runtime** (Colab: Runtime → Change runtime type → GPU; Kaggle: Settings → Accelerator → GPU).
2. Optional: mount Google Drive / attach the CUB-200-2011 dataset to skip the automatic download.
3. Click **Run All**. Default full run: **50 epochs for Base U-Net + 50 epochs for Attention U-Net** on 15,582 augmented training samples per epoch; expect several hours (save outputs/checkpoints to Drive if needed).
4. For a quick pipeline check set environment variable `CSE428_SMOKE=1` before launching the kernel: 1 epoch, 2 train batches, 1 val/test batch, batch size 4, augmentation factor 1.

**Notes** — PyTorch is expected preinstalled on Colab/Kaggle (do not reinstall torch). Batch size is chosen automatically: **16 for CUDA, 8 for Intel XPU (B580), 4 for CPU** (local B580 benchmark: batch 8 is near the speed optimum). All outputs go under `./outputs/` or `$CSE428_OUTPUT_DIR` if set.

Dataset: https://www.vision.caltech.edu/datasets/cub_200_2011/
U-Net: https://arxiv.org/abs/1505.04597 · Attention U-Net: https://arxiv.org/abs/1804.03999

### Cell 2 — Markdown — Cell 1 — Environment check & install missing packages

Checks that all libraries needed by the notebook are importable (Albumentations, seaborn, scikit-learn, OpenCV headless, PyYAML, tqdm). Installs **only missing** non-torch packages with pip. It does NOT reinstall PyTorch, so the preinstalled CUDA build on Colab/Kaggle (and the XPU build locally) is preserved. Torch/torchvision/torchaudio must already be present. Output: package setup check printed.

### Cell 3 — Code — Cell 1 — Environment check & install missing packages

Checks that all libraries needed by the notebook are importable (Albumentations, seaborn, scikit-learn, OpenCV headless, PyYAML, tqdm). Installs **only missing** non-torch packages with pip. It does NOT reinstall PyTorch, so the preinstalled CUDA build on Colab/Kaggle (and the XPU build locally) is preserved. Torch/torchvision/torchaudio must already be present. Output: package setup check printed.

*Code cell index 3 in the notebook; code is inline and ready to run.*

### Cell 4 — Markdown — Cell 2 — Imports, device detection, global configuration, seed

Imports everything used later (no `birdseg` package imports — all code is inline). Detects the compute device: **CUDA** on Colab/Kaggle, **XPU** on the local Intel Arc B580, otherwise CPU. Reads the global config: image size 256×256, threshold 128, 200 classes, validation split 0.15, learning rate 1e-3, JointLoss weights 1.0 seg / 0.5 cls, 50 epochs, augmentation factor 3, patience 10. Sets batch/worker limits for a smoke run when `CSE428_SMOKE=1`. Defines the AMP policy (`autocast_context`: bfloat16 on XPU with no scaler, float16 + GradScaler on CUDA, disabled on CPU), seeds all RNGs, creates output folders.

### Cell 5 — Code — Cell 2 — Imports, device detection, global configuration, seed

Imports everything used later (no `birdseg` package imports — all code is inline). Detects the compute device: **CUDA** on Colab/Kaggle, **XPU** on the local Intel Arc B580, otherwise CPU. Reads the global config: image size 256×256, threshold 128, 200 classes, validation split 0.15, learning rate 1e-3, JointLoss weights 1.0 seg / 0.5 cls, 50 epochs, augmentation factor 3, patience 10. Sets batch/worker limits for a smoke run when `CSE428_SMOKE=1`. Defines the AMP policy (`autocast_context`: bfloat16 on XPU with no scaler, float16 + GradScaler on CUDA, disabled on CPU), seeds all RNGs, creates output folders.

*Code cell index 5 in the notebook; code is inline and ready to run.*

### Cell 6 — Markdown — Cell 3 — Locate or download + extract CUB-200-2011

Searches common locations first, walking the current directory and up to 3 parent directories (so running from `notebooks/` still finds `../data/raw/CUB_200_2011`), plus `CSE428_DATA_ROOT`, Colab `/content/...`, Kaggle `/kaggle/input/...`). If a valid CUB folder (images/, segmentations/ + five metadata files) is not found, downloads the images archive from the fast.ai mirror (official MD5) and the segmentations archive from CaltechDATA using **parallel HTTP Range chunks** (our verified method), verifies MD5s, then extracts into the working directory. This cell prints the resolved DATA_ROOT and image/mask counts. Requires internet only when the dataset is missing; `curl` + `tarfile` are used.

### Cell 7 — Code — Cell 3 — Locate or download + extract CUB-200-2011

Searches common locations first (`CSE428_DATA_ROOT`, `./data/raw/CUB_200_2011`, `./CUB_200_2011`, Colab `/content/...`, Kaggle `/kaggle/input/...`). If a valid CUB folder (images/, segmentations/ + five metadata files) is not found, downloads the images archive from the fast.ai mirror (official MD5) and the segmentations archive from CaltechDATA using **parallel HTTP Range chunks** (our verified method), verifies MD5s, then extracts into the working directory. This cell prints the resolved DATA_ROOT and image/mask counts. Requires internet only when the dataset is missing; `curl` + `tarfile` are used.

*Code cell index 7 in the notebook; code is inline and ready to run.*

### Cell 8 — Markdown — Cell 4 — Metadata validation & stratified train/val/test manifest

Reads the five official metadata files (classes, images, labels, split, bounding boxes), converts ids to 0-based, joins them and checks integrity. Then builds a deterministic stratified split from the official training images only: 85% train / 15% val with a fixed seed; the official test set is never touched. The CSV `splits.csv` is saved under `outputs/interim/` and reused if already valid. Prints the split counts.

### Cell 9 — Code — Cell 4 — Metadata validation & stratified train/val/test manifest

Reads the five official metadata files (classes, images, labels, split, bounding boxes), converts ids to 0-based, joins them and checks integrity. Then builds a deterministic stratified split from the official training images only: 85% train / 15% val with a fixed seed; the official test set is never touched. The CSV `splits.csv` is saved under `outputs/interim/` and reused if already valid. Prints the split counts.

*Code cell index 9 in the notebook; code is inline and ready to run.*

### Cell 10 — Markdown — Cell 5 — Synchronized train augmentation & deterministic eval transforms

Defines the transforms used by the dataset: training uses Albumentations dual image+mask transforms (horizontal flip 50%, random affine scale 0.8–1.2 + rotation ±15° with nearest-neighbour mask, brightness/contrast ±0.2), image-only Gaussian noise σ=0.01, then ImageNet normalization. Validation/test use normalization only. Spatial transforms are applied to both image and mask with the same random parameters; masks stay binary. The contract is float32 image HWC in [0,1] → normalized float32.

### Cell 11 — Code — Cell 5 — Synchronized train augmentation & deterministic eval transforms

Defines the transforms used by the dataset: training uses Albumentations dual image+mask transforms (horizontal flip 50%, random affine scale 0.8–1.2 + rotation ±15° with nearest-neighbour mask, brightness/contrast ±0.2), image-only Gaussian noise σ=0.01, then ImageNet normalization. Validation/test use normalization only. Spatial transforms are applied to both image and mask with the same random parameters; masks stay binary. The contract is float32 image HWC in [0,1] → normalized float32.

*Code cell index 11 in the notebook; code is inline and ready to run.*

### Cell 12 — Markdown — Cell 6 — CUBDataset, repeated training dataset, DataLoaders

Defines `CUBDataset` (loads RGB image + grayscale mask; bilinear image resize, nearest mask resize; binary threshold >=128; optional transform; returns tensors image (3,256,256) and mask (1,256,256) with label/class name paths/bbox). `RepeatedDataset` repeats training indices by `AUG_FACTOR` (3 full / 1 smoke) so each image is trained with fresh random augmentation each time; validation/test are not augmented/repeated. Builds train/val/test DataLoaders; smoke mode limits batches with `LimitBatches` and uses 0 workers.

### Cell 13 — Code — Cell 6 — CUBDataset, repeated training dataset, DataLoaders

Defines `CUBDataset` (loads RGB image + grayscale mask; bilinear image resize, nearest mask resize; binary threshold >=128; optional transform; returns tensors image (3,256,256) and mask (1,256,256) with label/class name paths/bbox). `RepeatedDataset` repeats training indices by `AUG_FACTOR` (3 full / 1 smoke) so each image is trained with fresh random augmentation each time; validation/test are not augmented/repeated. Builds train/val/test DataLoaders; smoke mode limits batches with `LimitBatches` and uses 0 workers.

*Code cell index 13 in the notebook; code is inline and ready to run.*

### Cell 14 — Markdown — Cell 7 — Dataset EDA: split summary & class distribution

Shows the three split sizes (train 5,194 / val 800 / test 5,794) and a bar chart of training images per class. Confirms 200 classes and reports min/max/mean training images per class (25–26, nearly balanced) — this is the 'load the data and observe the class distribution' requirement. Saves `class_distribution.png`.

### Cell 15 — Code — Cell 7 — Dataset EDA: split summary & class distribution

Shows the three split sizes (train 5,194 / val 800 / test 5,794) and a bar chart of training images per class. Confirms 200 classes and reports min/max/mean training images per class (25–26, nearly balanced) — this is the 'load the data and observe the class distribution' requirement. Saves `class_distribution.png`.

*Code cell index 15 in the notebook; code is inline and ready to run.*

### Cell 16 — Markdown — Cell 8 — Required 3×3 grid: 9 random indices with red mask overlays

Defines `mask_overlay` (red transparent color where mask > 0.5). Draws 9 random training indices (seed 42) as a **3×3 grid**; each subplot shows the RGB image with the ground-truth binary mask overlaid and the class name as its title — matching the project guidelines' first figure format. Saves `mask_overlay_grid_3x3.png` and prints the sampled indices/class names.

### Cell 17 — Code — Cell 8 — Required 3×3 grid: 9 random indices with red mask overlays

Defines `mask_overlay` (red transparent color where mask > 0.5). Draws 9 random training indices (seed 42) as a **3×3 grid**; each subplot shows the RGB image with the ground-truth binary mask overlaid and the class name as its title — matching the project guidelines' first figure format. Saves `mask_overlay_grid_3x3.png` and prints the sampled indices/class names.

*Code cell index 17 in the notebook; code is inline and ready to run.*

### Cell 18 — Markdown — Cell 9 — Mask processing proof: raw uint8 certainty mask → binary at threshold 128

Loads the raw grayscale segmentation PNG for one sample, shows it is multi-level uint8 (not binary), and compares the original image, the raw mask, and the binary result of `raw_mask >= 128`. Verifies that the dataset's mask equals the nearest-resized raw mask thresholded at 128. Saves `mask_threshold_example.png`.

### Cell 19 — Code — Cell 9 — Mask processing proof: raw uint8 certainty mask → binary at threshold 128

Loads the raw grayscale segmentation PNG for one sample, shows it is multi-level uint8 (not binary), and compares the original image, the raw mask, and the binary result of `raw_mask >= 128`. Verifies that the dataset's mask equals the nearest-resized raw mask thresholded at 128. Saves `mask_threshold_example.png`.

*Code cell index 19 in the notebook; code is inline and ready to run.*

### Cell 20 — Markdown — Cell 10 — Mask coverage statistics

Measures the fraction of bird (foreground) pixels in every training mask after resize + threshold (smoke run samples 100 for speed). Prints mean/std/min/max/median/percentiles and plots a histogram. The small foreground fraction (~13% mean) explains why we combine BCE + Dice loss. Saves `mask_coverage_distribution.png`.

### Cell 21 — Code — Cell 10 — Mask coverage statistics

Measures the fraction of bird (foreground) pixels in every training mask after resize + threshold (smoke run samples 100 for speed). Prints mean/std/min/max/median/percentiles and plots a histogram. The small foreground fraction (~13% mean) explains why we combine BCE + Dice loss. Saves `mask_coverage_distribution.png`.

*Code cell index 21 in the notebook; code is inline and ready to run.*

### Cell 22 — Markdown — Cell 11 — Augmentation preview (train only, image + mask stay aligned)

Takes one untransformed training sample and applies `TrainTransforms` 3 times. Each panel is de-normalized back to RGB with the red mask overlay: the bird and mask stay aligned after flip/rotation/scale, and brightness/contrast/noise only alter the image. Validation/test never use these random transforms (they use `EvalTransforms` = normalize only). Saves `augmentation_preview.png`.

### Cell 23 — Code — Cell 11 — Augmentation preview (train only, image + mask stay aligned)

Takes one untransformed training sample and applies `TrainTransforms` 3 times. Each panel is de-normalized back to RGB with the red mask overlay: the bird and mask stay aligned after flip/rotation/scale, and brightness/contrast/noise only alter the image. Validation/test never use these random transforms (they use `EvalTransforms` = normalize only). Saves `augmentation_preview.png`.

*Code cell index 23 in the notebook; code is inline and ready to run.*

### Cell 24 — Markdown — Cell 12 — Base U-Net architecture (double conv, down, up, U-Net)

Defines the Base U-Net exactly as in the project package: `DoubleConv` (two Conv3×3–BatchNorm–ReLU), `DownBlock` (MaxPool2d(2)+DoubleConv), bilinear `UpBlock` (upsample → center-match to skip → concat → DoubleConv) and `UNet` (encoder 64→128→256→512, bottleneck 1024, decoder 512→256→128→64, 1×1 conv). `forward` returns **raw segmentation logits**; `get_encoder_features` returns pooled bottleneck (B,1024); `forward_with_features` returns logits + bottleneck in one encoder pass. The output has no sigmoid.

### Cell 25 — Code — Cell 12 — Base U-Net architecture (double conv, down, up, U-Net)

Defines the Base U-Net exactly as in the project package: `DoubleConv` (two Conv3×3–BatchNorm–ReLU), `DownBlock` (MaxPool2d(2)+DoubleConv), bilinear `UpBlock` (upsample → center-match to skip → concat → DoubleConv) and `UNet` (encoder 64→128→256→512, bottleneck 1024, decoder 512→256→128→64, 1×1 conv). `forward` returns **raw segmentation logits**; `get_encoder_features` returns pooled bottleneck (B,1024); `forward_with_features` returns logits + bottleneck in one encoder pass. The output has no sigmoid.

*Code cell index 25 in the notebook; code is inline and ready to run.*

### Cell 26 — Markdown — Cell 13 — Classifier head and joint Base U-Net model

Defines `ClassifierHead` (Linear 1024→512 → BatchNorm1d → ReLU → Dropout → Linear 512→256 → BN → ReLU → Dropout → Linear 256→200; raw logits, no softmax). `UNetWithClassifier` wraps `UNet` + `ClassifierHead`, calls `unet.forward_with_features(x)` once, and returns `(seg_logits, class_logits)`; both losses are trained together by one optimizer. The classifier head is the same architecture used later by Attention U-Net.

### Cell 27 — Code — Cell 13 — Classifier head and joint Base U-Net model

Defines `ClassifierHead` (Linear 1024→512 → BatchNorm1d → ReLU → Dropout → Linear 512→256 → BN → ReLU → Dropout → Linear 256→200; raw logits, no softmax). `UNetWithClassifier` wraps `UNet` + `ClassifierHead`, calls `unet.forward_with_features(x)` once, and returns `(seg_logits, class_logits)`; both losses are trained together by one optimizer. The classifier head is the same architecture used later by Attention U-Net.

*Code cell index 27 in the notebook; code is inline and ready to run.*

### Cell 28 — Markdown — Cell 14 — Attention gate, Attention U-Net, same classifier head, model factory

Defines the additive attention gate from Oktay et al.: 1×1 conv+BN for gate (`W_g`) and skip (`W_x`), add them, ReLU, 1×1 conv+BN+Sigmoid → alpha in [0,1]; the skip is multiplied by alpha. `AttentionUpBlock` applies this before concatenating each skip. `AttentionUNet` inherits the same encoder, bottleneck and output head from `UNet` and only replaces the 4 decoder blocks with attention-gated ones. `AttentionUNetWithClassifier` wraps it with the **same** `ClassifierHead` (1024→512→256→200) and returns raw logits. `build_joint_model(backbone)` builds either joint model from the global config. Prints parameter counts: Base ≈32.09M, Attention ≈32.62M.

### Cell 29 — Code — Cell 14 — Attention gate, Attention U-Net, same classifier head, model factory

Defines the additive attention gate from Oktay et al.: 1×1 conv+BN for gate (`W_g`) and skip (`W_x`), add them, ReLU, 1×1 conv+BN+Sigmoid → alpha in [0,1]; the skip is multiplied by alpha. `AttentionUpBlock` applies this before concatenating each skip. `AttentionUNet` inherits the same encoder, bottleneck and output head from `UNet` and only replaces the 4 decoder blocks with attention-gated ones. `AttentionUNetWithClassifier` wraps it with the **same** `ClassifierHead` (1024→512→256→200) and returns raw logits. `build_joint_model(backbone)` builds either joint model from the global config. Prints parameter counts: Base ≈32.09M, Attention ≈32.62M.

*Code cell index 29 in the notebook; code is inline and ready to run.*

### Cell 30 — Markdown — Cell 15 — Joint loss: Dice + BCE-with-logits + CrossEntropy

Defines `DiceLoss` (soft Dice on per-sample masks; smooth=1), `BCEDiceLoss` = 0.5×BCEWithLogitsLoss on raw seg logits + 0.5×Dice on sigmoid probabilities (AMP-safe), and `JointLoss` = `SEG_WEIGHT × seg_loss + CLS_WEIGHT × CrossEntropy(class_logits, labels)` with weights 1.0 and 0.5. Returns `{'total','seg','cls'}`. Raw logits are used everywhere; sigmoid is applied only for probabilities/metrics.

### Cell 31 — Code — Cell 15 — Joint loss: Dice + BCE-with-logits + CrossEntropy

Defines `DiceLoss` (soft Dice on per-sample masks; smooth=1), `BCEDiceLoss` = 0.5×BCEWithLogitsLoss on raw seg logits + 0.5×Dice on sigmoid probabilities (AMP-safe), and `JointLoss` = `SEG_WEIGHT × seg_loss + CLS_WEIGHT × CrossEntropy(class_logits, labels)` with weights 1.0 and 0.5. Returns `{'total','seg','cls'}`. Raw logits are used everywhere; sigmoid is applied only for probabilities/metrics.

*Code cell index 31 in the notebook; code is inline and ready to run.*

### Cell 32 — Markdown — Cell 16 — Required metrics + evaluation function

Defines `SegmentationMetrics`: per-image foreground IoU (mean = mIoU) and Dice; raw logits are sigmoided and thresholded at > 0.5; an image with both mask and prediction empty counts as IoU=1. `ClassificationMetrics`: top-1 accuracy, top-5 accuracy, macro precision, macro recall, macro F1 (macro over all 200 classes, zero_division=0 via sklearn) and a 200×200 confusion matrix (rows=true). `compute_iou_single` computes IoU for one image (used by demo). `evaluate_model` loops a DataLoader with no gradients and returns `mIoU, mean_Dice, top1_acc, top5_acc, macro_precision, macro_recall, macro_f1, loss, seg_loss, cls_loss, confusion_matrix, num_samples`.

### Cell 33 — Code — Cell 16 — Required metrics + evaluation function

Defines `SegmentationMetrics`: per-image foreground IoU (mean = mIoU) and Dice; raw logits are sigmoided and thresholded at > 0.5; an image with both mask and prediction empty counts as IoU=1. `ClassificationMetrics`: top-1 accuracy, top-5 accuracy, macro precision, macro recall, macro F1 (macro over all 200 classes, zero_division=0 via sklearn) and a 200×200 confusion matrix (rows=true). `compute_iou_single` computes IoU for one image (used by demo). `evaluate_model` loops a DataLoader with no gradients and returns `mIoU, mean_Dice, top1_acc, top5_acc, macro_precision, macro_recall, macro_f1, loss, seg_loss, cls_loss, confusion_matrix, num_samples`.

*Code cell index 33 in the notebook; code is inline and ready to run.*

### Cell 34 — Markdown — Cell 17 — Training engine: AMP, scheduler, early stopping, checkpointing, evaluation

`run_training(model, train_loader, val_loader, name, epochs)` trains the joint model: Adam(lr=1e-3, wd=1e-4) → CosineAnnealingLR → per-batch JointLoss → device-aware autocast (XPU bfloat16 / CUDA float16+GradScaler / CPU off) → gradient clip norm 1.0 → optimizer step. After each epoch it evaluates validation loss + metrics, steps the scheduler, logs losses/mIoU/top-1/top-5, saves the best checkpoint to `outputs/checkpoints/<name>_best.pt`, saves full history to `outputs/runs/<name>_history.json`, applies early stopping (patience 10) and reloads best weights at the end.

### Cell 35 — Code — Cell 17 — Training engine: AMP, scheduler, early stopping, checkpointing, evaluation

`run_training(model, train_loader, val_loader, name, epochs)` trains the joint model: Adam(lr=1e-3, wd=1e-4) → CosineAnnealingLR → per-batch JointLoss → device-aware autocast (XPU bfloat16 / CUDA float16+GradScaler / CPU off) → gradient clip norm 1.0 → optimizer step. After each epoch it evaluates validation loss + metrics, steps the scheduler, logs losses/mIoU/top-1/top-5, saves the best checkpoint to `outputs/checkpoints/<name>_best.pt`, saves full history to `outputs/runs/<name>_history.json`, applies early stopping (patience 10) and reloads best weights at the end.

*Code cell index 35 in the notebook; code is inline and ready to run.*

### Cell 36 — Markdown — Cell 18 — Train Base U-Net + classifier head jointly

Builds `UNetWithClassifier` (default 64,128,256,512 features, 200 classes, 32,093,897 params), moves it to the device, runs `run_training(..., name='unet', epochs=EPOCHS)` and evaluates on the test split with the same JointLoss. Prints the required test metrics (mIoU, mean Dice, top-1, top-5, macro P/R/F1, loss), saves `unet_test_metrics.json` and `unet_confusion_matrix.npy`, then frees the model/GPU memory before Attention U-Net. A wall-clock timer wraps the training call in try/finally, so the Base U-Net training time is printed even if the run is interrupted; test evaluation is timed separately and the timing is stored in the history JSON.

### Cell 37 — Code — Cell 18 — Train Base U-Net + classifier head jointly

Builds `UNetWithClassifier` (default 64,128,256,512 features, 200 classes, 32,093,897 params), moves it to the device, runs `run_training(..., name='unet', epochs=EPOCHS)` and evaluates on the test split with the same JointLoss. Prints the required test metrics (mIoU, mean Dice, top-1, top-5, macro P/R/F1, loss), saves `unet_test_metrics.json` and `unet_confusion_matrix.npy`, then frees the model/GPU memory before Attention U-Net. A wall-clock timer wraps the training call in try/finally, so the Base U-Net training time is printed even if the run is interrupted; test evaluation is timed separately and the timing is stored in the history JSON.

*Code cell index 37 in the notebook; code is inline and ready to run.*

### Cell 38 — Markdown — Cell 19 — Train Attention U-Net + the same classifier head jointly

Repeats the same training/evaluation flow for `AttentionUNetWithClassifier` (32,619,509 params; same data, split, augmentation, loss weights and seed for a fair comparison). Attention gates filter all 4 skip connections; the same `ClassifierHead` is attached to the encoder bottleneck. Saves `attention_unet_test_metrics.json` + `attention_unet_confusion_matrix.npy`. The trained attention model is kept for the demo inference cell. Timers report Attention U-Net training time and test evaluation time separately; timing is stored in the history JSON and later summarized.

### Cell 39 — Code — Cell 19 — Train Attention U-Net + the same classifier head jointly

Repeats the same training/evaluation flow for `AttentionUNetWithClassifier` (32,619,509 params; same data, split, augmentation, loss weights and seed for a fair comparison). Attention gates filter all 4 skip connections; the same `ClassifierHead` is attached to the encoder bottleneck. Saves `attention_unet_test_metrics.json` + `attention_unet_confusion_matrix.npy`. The trained attention model is kept for the demo inference cell. Timers report Attention U-Net training time and test evaluation time separately; timing is stored in the history JSON and later summarized.

*Code cell index 39 in the notebook; code is inline and ready to run.*

### Cell 40 — Markdown — Cell 20 — Required training + validation loss curves

Plots 4 subplots per model: **total loss**, **segmentation loss**, **classification loss**, and **mIoU**, each as train (blue) vs validation (red) curves over epochs. Uses the saved histories from both model runs and saves `base_unet_training_curves.png` / `attention_unet_training_curves.png` in `outputs/figures/`. These are the training and validation loss curves required by the reporting guidelines.

### Cell 41 — Code — Cell 20 — Required training + validation loss curves

Plots 4 subplots per model: **total loss**, **segmentation loss**, **classification loss**, and **mIoU**, each as train (blue) vs validation (red) curves over epochs. Uses the saved histories from both model runs and saves `base_unet_training_curves.png` / `attention_unet_training_curves.png` in `outputs/figures/`. These are the training and validation loss curves required by the reporting guidelines.

*Code cell index 41 in the notebook; code is inline and ready to run.*

### Cell 42 — Markdown — Cell 21 — Required test metrics, Base vs Attention comparison & confusion-matrix heatmaps

Builds the test metric table for both models: **mIoU**, mean Dice, **top-1**, **top-5**, **macro precision**, **macro recall**, **macro F1**, loss. Shows the Base U-Net vs Attention U-Net comparison table and saves `comparison_table.csv`. Then plots the 200×200 **confusion matrix heatmap** for each model (row-normalized counts via seaborn) and saves both PNGs. All required reporting metrics are visible in this notebook.

### Cell 43 — Code — Cell 21 — Required test metrics, Base vs Attention comparison & confusion-matrix heatmaps

Builds the test metric table for both models: **mIoU**, mean Dice, **top-1**, **top-5**, **macro precision**, **macro recall**, **macro F1**, loss. Shows the Base U-Net vs Attention U-Net comparison table and saves `comparison_table.csv`. Then plots the 200×200 **confusion matrix heatmap** for each model (row-normalized counts via seaborn) and saves both PNGs. All required reporting metrics are visible in this notebook.

*Code cell index 43 in the notebook; code is inline and ready to run.*

### Cell 44 — Markdown — Cell 22 — Required demo: any/random image index → class prediction + mask overlays

Defines `predict_and_show(index)` using the trained `attention_model`. For 3 random test **indices** (seed 42) it runs the model on the normalized image, computes `probs = sigmoid(seg_logits)`, predicts the class via argmax, computes IoU and plots the exact required 3-panel figure: `Original image` | `Image + True mask overlay` | `Image + Predict mask overlay`, with suptitle `Original class - "..." / Predicted class - "..." / IoU - XX.X%`. Saves `demo_<index>.png` and prints class names + IoU. Change the argument of `predict_and_show(...)` to inspect any test index.

### Cell 45 — Code — Cell 22 — Required demo: any/random image index → class prediction + mask overlays

Defines `predict_and_show(index)` using the trained `attention_model`. For 3 random test **indices** (seed 42) it runs the model on the normalized image, computes `probs = sigmoid(seg_logits)`, predicts the class via argmax, computes IoU and plots the exact required 3-panel figure: `Original image` | `Image + True mask overlay` | `Image + Predict mask overlay`, with suptitle `Original class - "..." / Predicted class - "..." / IoU - XX.X%`. Saves `demo_<index>.png` and prints class names + IoU. Change the argument of `predict_and_show(...)` to inspect any test index.

*Code cell index 45 in the notebook; code is inline and ready to run.*

### Cell 46 — Markdown — Cell 23 — Save final summary artifacts & list outputs

Writes `results_summary.json` (device, smoke flag, epochs, batch size, augmentation factor, split counts, test metrics of both models, demo results) and prints all files produced under the output directory: curves, confusion heatmaps, EDA/mask/augmentation figures, demo predictions, checkpoints and histories. Also prints and saves per-model training times and the TOTAL training time (seconds/minutes/hours) into results_summary.json. This is the final artifact list for submission/presentation.

### Cell 47 — Code — Cell 23 — Save final summary artifacts & list outputs

Writes `results_summary.json` (device, smoke flag, epochs, batch size, augmentation factor, split counts, test metrics of both models, demo results) and prints all files produced under the output directory: curves, confusion heatmaps, EDA/mask/augmentation figures, demo predictions, checkpoints and histories. Also prints and saves per-model training times and the TOTAL training time (seconds/minutes/hours) into results_summary.json. This is the final artifact list for submission/presentation.

*Code cell index 47 in the notebook; code is inline and ready to run.*

### Cell 48 — Markdown — Conclusion — what to look for in this notebook

This self-contained notebook covers every minimum expectation of the project guidelines:
- **Dataset exploration & mask processing**: Cells 7–10 (class distribution, 9 random indices in a 3×3 grid with red mask overlays, raw uint8 mask vs binary threshold-128 proof, mask coverage statistics).
- **Augmentation (train only)**: Cell 5 transforms, Cell 6 repeated train dataset (factor 3), Cell 11 preview.
- **Segmentation (Base U-Net) + classifier head, trained together**: Cells 12–18.
- **Segmentation (Attention U-Net) + the same classifier head, trained together again**: Cell 14 + Cell 19.
- **Reporting metrics**: Cell 20 training + validation loss curves; Cell 21 mIoU, top-1, top-5, macro precision/recall/F1, confusion matrix heatmaps, Base vs Attention table.
- **Demo**: Cell 22 takes an image index and displays the required 3-panel output with original/predicted class and IoU.

The full run uses 50 epochs for both models; if you set `CSE428_SMOKE=1` you get a fast 1-epoch smoke pass for checking the pipeline. The modular `src/birdseg` package and `notebooks/01_eda.ipynb` / `04_results.ipynb` remain available for development, but they are NOT required to run this notebook.

*Companion documentation: `notebooks/CSE428_Final_Project_CELL_GUIDE.md` explains every cell and what it does.*

