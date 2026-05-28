# DINOv2 + UPerNet Semantic Segmentation

> **Unofficial PyTorch implementation** of the DINOv2 segmentation approach described in:
> *DINOv2: Learning Robust Visual Features without Supervision* — Oquab et al., Meta AI (2023)

The model uses a **frozen DINOv2 ViT backbone** with a **Feature2Pyramid neck** and a **UPerNet decode head**, closely following the mmseg DINOv2 configuration from the original paper.

---

## Architecture

```
Input Image
    │
    ▼
┌─────────────────────────────────┐
│  DINOv2 ViT Backbone (frozen)   │  ViT-S / B / L / G  (patch=14)
│  → 4 intermediate layer outputs │
└────────────────┬────────────────┘
                 │
    ┌────────────▼────────────┐
    │  Feature2Pyramid Neck   │  4× / 2× / 1× / 0.5× rescale
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐     ┌──────────────┐
    │   UPerHead (main)       │     │  AuxHead      │  (train only)
    │   PPM + FPN + Conv      │     │  Conv3×3      │
    └────────────┬────────────┘     └──────┬────────┘
                 │                         │
          main_logits               aux_logits (×0.4)
```

---

## Setup

```bash
pip install torch torchvision
pip install albumentations opencv-python matplotlib tqdm
# optional — for ONNX export/verify
pip install onnx onnxruntime onnx-simplifier
```

---

## Dataset Structure

The dataset should be organised as follows (see `config.py` for `DATA_DIR`):

```
ConvertedDataset/
├── train/
│   ├── images/    # RGB images (.jpg / .png)
│   └── masks/     # Grayscale label masks (same filename)
└── val/
    ├── images/
    └── masks/
```

**Classes** (defined in `config.py`):

| ID | Name       | Color   |
|----|------------|---------|
| 0  | background | Black   |
| 1  | Laser      | Red     |
| 2  | Metal      | Green   |
| 3  | Point      | Blue    |

Pixels with label `255` are ignored during training and evaluation.

---

## Configuration

All hyperparameters live in [config.py](config.py). Key settings:

| Parameter         | Default           | Description                                  |
|-------------------|-------------------|----------------------------------------------|
| `BACKBONE_SIZE`   | `dinov2_vits14`   | ViT variant: `small`, `base`, `large`, `giant` |
| `IMAGE_SIZE`      | `336`             | Input resolution (must be divisible by 14)   |
| `BATCH_SIZE`      | `8`               |                                              |
| `EPOCHS`          | `100`             |                                              |
| `LR`              | `1e-3`            | AdamW learning rate                          |
| `DECODER_CHANNELS`| `512`             | UPerHead channel width                       |
| `AUX_LOSS_WEIGHT` | `0.4`             | Auxiliary head loss weight (paper default)   |
| `WARMUP_EPOCHS`   | `10`              | Linear LR warmup epochs                      |
| `SCHEDULER`       | `cosine`          | `cosine` or `multistep`                      |
| `PATIENCE`        | `15`              | Early stopping patience (0 = disabled)       |

**Available backbones:**

| Key             | Embed dim | Params  | Layers tapped   |
|-----------------|-----------|---------|-----------------|
| `dinov2_vits14` | 384       | ~22 M   | [2, 5, 8, 11]   |
| `dinov2_vitb14` | 768       | ~86 M   | [2, 5, 8, 11]   |
| `dinov2_vitl14` | 1024      | ~307 M  | [5, 11, 17, 23] |
| `dinov2_vitg14` | 1536      | ~632 M  | [9, 19, 29, 39] |

Only the neck, decode head, and auxiliary head are trained — the backbone is always frozen.

---

## Training

```bash
python train.py
```

Checkpoints are saved to `OUTPUT_DIR` (`checkpoints/` by default):

| File              | Saved when                                  |
|-------------------|---------------------------------------------|
| `best.pth`        | New highest validation mIoU                 |
| `last.pth`        | End of training                             |
| `epoch_NNN.pth`   | Every `SAVE_EVERY` epochs (if configured)   |

---

## Inference

**Single image:**

```bash
python infer_image.py path/to/image.png
python infer_image.py path/to/image.png --weights checkpoints/best.pth --out result.png
```

**Batch folder:**

```bash
python infer_folder.py path/to/images/
python infer_folder.py path/to/images/ --weights checkpoints/best.pth --batch 8 --out InferenceOutput/
```

---

## ONNX Export

```bash
python convert_to_onnx.py
python convert_to_onnx.py --weights checkpoints/best.pth --out model.onnx --verify --simplify
```

The model is exported with a **fixed input shape** `(1, 3, IMAGE_SIZE, IMAGE_SIZE)`. Dynamic axes are not used, which improves inference compatibility.

---

## Metrics

Evaluation uses a confusion-matrix-based `SegMetrics` class ([metrics.py](metrics.py)):

- **mIoU** — mean Intersection over Union across all valid classes
- **Pixel Accuracy** — fraction of correctly classified pixels

Pixels with `label == 255` (`IGNORE_INDEX`) are excluded from both metrics.

---

## References

- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) — Oquab et al., Meta AI (2023) · [Meta AI Blog](https://ai.meta.com/blog/dino-v2-computer-vision-self-supervised-learning/)
- [Unified Perceptual Parsing for Scene Understanding](https://arxiv.org/abs/1807.10221) — Xiao et al. (UPerNet)
- [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) — Official DINOv2 repository
