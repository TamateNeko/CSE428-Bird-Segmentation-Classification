# CSE428 Fall 2026 — Bird Segmentation & Classification

Course project on the [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) dataset.

**Goal:** segment the bird (binary mask, threshold 128) and classify the species (200 classes)
with a joint model — first a Base U-Net + classifier head, then an Attention U-Net + the same classifier head.

**Status:** 🧱 Skeleton only. No code has been implemented yet.
The full module-by-module plan is in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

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
