"""
Single-image inference.

Usage:
    python infer_image.py path/to/image.png
    python infer_image.py path/to/image.png --weights checkpoints/best.pth --out result.png
"""

import argparse
import numpy as np
import cv2
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import matplotlib.pyplot as plt

import config
from model import DINOv2Segmentation


# ── helpers ───────────────────────────────────────────────────────────────────

def _get_transform() -> A.Compose:
    return A.Compose([
        A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
        A.Normalize(mean=config.MEAN, std=config.STD, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def _load_model(weights_path: str, device: str) -> DINOv2Segmentation:
    model = DINOv2Segmentation().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def _colorize(pred: np.ndarray) -> np.ndarray:
    """Map class-index mask to RGB colour image."""
    color = np.zeros((*pred.shape, 3), dtype=np.uint8)
    for label_id, rgb in config.id2color.items():
        color[pred == label_id] = rgb
    return color


def run_inference(model, image_path: str, device: str):
    """
    Returns:
        original : (H, W, 3) uint8 RGB
        pred     : (H, W)    uint8 class indices (original resolution)
    """
    original  = np.array(Image.open(image_path).convert("RGB"))
    transform = _get_transform()

    inp = transform(image=original)["image"].float().unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(inp)

    pred_at_input = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # Restore to original image size
    h, w = original.shape[:2]
    pred = cv2.resize(pred_at_input, (w, h), interpolation=cv2.INTER_NEAREST)

    return original, pred


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DINOv2 segmentation inference")
    parser.add_argument("image",    help="path to input image")
    parser.add_argument("--weights", default="checkpoints/best.pth",
                        help="model weights (default: checkpoints/best.pth)")
    parser.add_argument("--out",    default=None,
                        help="save visualisation to this path instead of showing it")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device  : {device}")
    print(f"Weights : {args.weights}")
    print(f"Image   : {args.image}")

    model = _load_model(args.weights, device)
    original, pred = run_inference(model, args.image, device)

    color_mask = _colorize(pred)
    overlay    = (original * 0.5 + color_mask * 0.5).astype(np.uint8)

    # ── legend ────────────────────────────────────────────────────────────────
    unique_ids = np.unique(pred)
    labels_found = [f"{config.id2label[i]}" for i in unique_ids]
    print(f"Classes : {', '.join(labels_found)}")

    # ── visualise ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original);   axes[0].set_title("Image");      axes[0].axis("off")
    axes[1].imshow(color_mask); axes[1].set_title("Prediction"); axes[1].axis("off")
    axes[2].imshow(overlay);    axes[2].set_title("Overlay");    axes[2].axis("off")

    fig.suptitle(
        "  ".join(
            f"[{config.id2label[i]}]"
            for i in sorted(config.id2color)
            if i in unique_ids
        )
    )
    plt.tight_layout()

    if args.out:
        plt.savefig(args.out, bbox_inches="tight", dpi=150)
        print(f"Saved   → {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
