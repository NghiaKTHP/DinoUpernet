"""
Batch folder inference.

Usage:
    python infer_folder.py path/to/images/
    python infer_folder.py path/to/images/ --weights checkpoints/best.pth --batch 8 --out InferenceOutput
"""

import argparse
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

import config
from model import DINOv2Segmentation

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ── dataset ───────────────────────────────────────────────────────────────────

class FolderDataset(Dataset):
    def __init__(self, folder: str):
        self.paths = sorted(
            p for p in Path(folder).iterdir()
            if p.suffix.lower() in IMG_EXTS
        )
        assert self.paths, f"No images found in {folder}"
        self.transform = A.Compose([
            A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
            A.Normalize(mean=config.MEAN, std=config.STD, max_pixel_value=255.0),
            ToTensorV2(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img  = np.array(Image.open(path).convert("RGB"))
        tensor = self.transform(image=img)["image"].float()
        return tensor, str(path)


# ── helpers ───────────────────────────────────────────────────────────────────

def _colorize(pred: np.ndarray) -> np.ndarray:
    color = np.zeros((*pred.shape, 3), dtype=np.uint8)
    for label_id, rgb in config.id2color.items():
        color[pred == label_id] = rgb
    return color


def _save_figure(original: np.ndarray, color_mask: np.ndarray,
                 pred_orig: np.ndarray, out_path: str, stem: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(original);   axes[0].set_title("Image");      axes[0].axis("off")
    axes[1].imshow(color_mask); axes[1].set_title("Prediction"); axes[1].axis("off")

    classes_found = "  ".join(
        f"[{config.id2label[i]}]" for i in np.unique(pred_orig) if i in config.id2label
    )
    fig.suptitle(f"{stem}  —  {classes_found}", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Batch folder inference")
    parser.add_argument("folder", nargs="?", default=r"ConvertedDataset\val\images", help="folder containing input images")
    parser.add_argument("--weights", default="checkpoints/last.pth")
    parser.add_argument("--batch",   type=int, default=8)
    parser.add_argument("--out",     default="InferenceOutput")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device  : {device}")
    print(f"Weights : {args.weights}")
    print(f"Folder  : {args.folder}")
    print(f"Output  : {args.out}")

    # Load model
    model = DINOv2Segmentation().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    dataset = FolderDataset(args.folder)
    loader  = DataLoader(dataset, batch_size=args.batch, shuffle=False,
                         num_workers=0, pin_memory=device == "cuda")

    print(f"Images  : {len(dataset)}")

    with torch.no_grad():
        for tensors, paths in tqdm(loader, desc="Inferring"):
            tensors = tensors.to(device, non_blocking=True)
            logits  = model(tensors)
            preds   = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)  # (B, H, W)

            for pred, img_path in zip(preds, paths):
                original = np.array(Image.open(img_path).convert("RGB"))
                h, w     = original.shape[:2]
                pred_orig = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
                color_mask = _colorize(pred_orig)

                stem     = Path(img_path).stem
                out_path = os.path.join(args.out, f"{stem}.png")
                _save_figure(original, color_mask, pred_orig, out_path, stem)

    print(f"Done. Saved {len(dataset)} figures -> {args.out}/")


if __name__ == "__main__":
    main()
