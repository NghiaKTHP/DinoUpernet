"""
Training and validation loops (one epoch each).
"""

import torch
from tqdm import tqdm

from metrics import SegMetrics


def train_one_epoch(model, loader, optimizer, criterion, device,
                    num_classes, ignore_index, aux_weight) -> tuple:
    """Returns (avg_loss, miou, pixel_acc)."""
    model.train()
    total_loss = 0.0
    metrics    = SegMetrics(num_classes, ignore_index)

    for images, masks in tqdm(loader, desc="  train", leave=False):
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device,  non_blocking=True)

        optimizer.zero_grad()
        main_logits, aux_logits = model(images)
        loss = criterion(main_logits, masks) + aux_weight * criterion(aux_logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        metrics.update(main_logits.detach().argmax(1), masks)

    n = len(loader.dataset)
    return total_loss / n, metrics.miou(), metrics.pixel_acc()


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes, ignore_index) -> tuple:
    """Returns (avg_loss, miou, pixel_acc)."""
    model.eval()
    total_loss = 0.0
    metrics    = SegMetrics(num_classes, ignore_index)

    for images, masks in tqdm(loader, desc="  val  ", leave=False):
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device,  non_blocking=True)

        logits = model(images)
        total_loss += criterion(logits, masks).item() * images.size(0)
        metrics.update(logits.argmax(dim=1), masks)

    n = len(loader.dataset)
    return total_loss / n, metrics.miou(), metrics.pixel_acc()
