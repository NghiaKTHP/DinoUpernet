"""
Dataset and data-loader utilities.

Folder structure expected:
    <DATA_DIR>/
        train/
            images/   *.png / *.jpg / ...   RGB images
            masks/    *.png / *.jpg / ...   uint8 masks
        val/
            images/
            masks/

Train transform (mmseg DINOv2 style):
    RandomScale [0.5x, 2.0x] → PadIfNeeded → RandomCrop → HFlip → ColorJitter → GaussianBlur → Normalize
Val transform:
    Resize → Normalize
"""

import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import (
    DATA_DIR, MEAN, STD, BATCH_SIZE, IMAGE_SIZE, NUM_WORKERS,
    IGNORE_INDEX, REDUCE_ZERO_LABEL,
    AUG_HFLIP_P, AUG_COLOR_JITTER_P,
    AUG_BRIGHTNESS_FACTOR, AUG_CONTRAST_FACTOR, AUG_SATURATION_FACTOR, AUG_HUE_FACTOR,
    AUG_GAUSSIAN_BLUR_LIMIT, AUG_GAUSSIAN_BLUR_P,
)

_IMG_EXTS  = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
_MASK_EXTS = ['.png', '.jpg', '.jpeg']


def get_transforms(split: str) -> A.Compose:
    if split == "train":
        _hue = AUG_HUE_FACTOR
        hue_limit = min(
            max(abs(_hue[0]), abs(_hue[1])) if isinstance(_hue, (list, tuple)) else abs(_hue),
            0.5,
        )
        return A.Compose([
            A.RandomScale(scale_limit=(-0.5, 1.0), p=1.0),
            A.PadIfNeeded(
                min_height=IMAGE_SIZE, min_width=IMAGE_SIZE,
                border_mode=0, value=0, mask_value=IGNORE_INDEX,
                position="random",
            ),
            A.RandomCrop(IMAGE_SIZE, IMAGE_SIZE),
            A.HorizontalFlip(p=AUG_HFLIP_P),
            A.ColorJitter(
                brightness=AUG_BRIGHTNESS_FACTOR,
                contrast=AUG_CONTRAST_FACTOR,
                saturation=AUG_SATURATION_FACTOR,
                hue=hue_limit,
                p=AUG_COLOR_JITTER_P,
            ),
            A.GaussianBlur(blur_limit=AUG_GAUSSIAN_BLUR_LIMIT, p=AUG_GAUSSIAN_BLUR_P),
            A.Normalize(mean=MEAN, std=STD, max_pixel_value=255.0),
            ToTensorV2(),
        ], is_check_shapes=False)

    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=MEAN, std=STD, max_pixel_value=255.0),
        ToTensorV2(),
    ], is_check_shapes=False)


class SegDataset(Dataset):
    def __init__(self, split: str):
        self.images_dir = os.path.join(DATA_DIR, split, "images")
        self.masks_dir  = os.path.join(DATA_DIR, split, "masks")
        self.transform  = get_transforms(split)

        self.filenames = sorted(
            f for f in os.listdir(self.images_dir)
            if os.path.splitext(f)[1].lower() in _IMG_EXTS
        )
        assert self.filenames, f"No images found in {self.images_dir}"

        self._mask_filenames = []
        missing = []
        for fname in self.filenames:
            stem = os.path.splitext(fname)[0]
            found = None
            for ext in _MASK_EXTS:
                candidate = os.path.join(self.masks_dir, stem + ext)
                if os.path.exists(candidate):
                    found = stem + ext
                    break
            if found is None:
                missing.append(fname)
            else:
                self._mask_filenames.append(found)

        if missing:
            raise RuntimeError(
                f"Missing masks for {len(missing)} images: {missing[:5]}"
                + ("..." if len(missing) > 5 else "")
            )

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        image = np.array(Image.open(os.path.join(self.images_dir, self.filenames[idx])).convert("RGB"))
        mask  = np.array(Image.open(os.path.join(self.masks_dir, self._mask_filenames[idx])))
        if mask.ndim == 3:
            mask = mask[..., 0]

        if REDUCE_ZERO_LABEL:
            # ADE20K: pixel 0 = unlabeled, class 1-N = semantic classes
            # Shift -1: class 1-N → 0-(N-1), pixel 0 → -1 → 255 (uint8 overflow)
            mask = mask.astype(np.int32) - 1
            mask = np.clip(mask, -1, 254)
            mask = mask.astype(np.uint8)

        t = self.transform(image=image, mask=mask)
        return t["image"].float(), t["mask"].long()


def get_loaders():
    train_ds = SegDataset("train")
    val_ds   = SegDataset("val")

    train_dl = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_dl = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    return train_dl, val_dl
