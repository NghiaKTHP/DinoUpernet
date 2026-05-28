"""
Training entry point.

Usage:
    python train.py

Key hyper-parameters live in config.py.
Checkpoints are saved to OUTPUT_DIR:
    best.pth  — highest val mIoU
    last.pth  — final epoch
    epoch_NNN.pth — periodic (if SAVE_EVERY > 0)
"""

import gc
import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR, LinearLR, SequentialLR

import config
from model    import DINOv2Segmentation
from datasets import get_loaders
from engine   import train_one_epoch, validate


def main():
    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    # ── data ──────────────────────────────────────────────────────────────────
    train_dl, val_dl = get_loaders()
    print(f"Train  : {len(train_dl.dataset)} images")
    print(f"Val    : {len(val_dl.dataset)} images")
    print(f"ReduceZeroLabel: {config.REDUCE_ZERO_LABEL}")

    # ── model ─────────────────────────────────────────────────────────────────
    model = DINOv2Segmentation(
        num_classes=config.NUM_CLASSES,
        decoder_channels=config.DECODER_CHANNELS,
        dropout=config.DROPOUT,
        pool_scales=config.POOL_SCALES,
    ).to(device)
    for p in model.backbone.parameters():
        p.requires_grad = False
    print("Backbone: frozen — training neck + decode_head + aux_head only")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Params : {trainable:,} trainable / {total:,} total\n")

    criterion = nn.CrossEntropyLoss(ignore_index=config.IGNORE_INDEX)

    # ── optimiser — neck + decode_head + aux_head only ─────────────────────────
    param_groups = [
        {"params": model.neck.parameters(),        "lr": config.LR, "weight_decay": 0.05, "name": "neck"},
        {"params": model.decode_head.parameters(), "lr": config.LR, "weight_decay": 0.05, "name": "decode_head"},
        {"params": model.aux_head.parameters(),    "lr": config.LR, "weight_decay": 0.05, "name": "aux_head"},
    ]
    optimizer = AdamW(param_groups)

    # ── LR scheduler ──────────────────────────────────────────────────────────
    warmup    = config.WARMUP_EPOCHS
    remaining = max(config.EPOCHS - warmup, 1)

    if config.SCHEDULER == "cosine":
        main_scheduler = CosineAnnealingLR(optimizer, T_max=remaining, eta_min=config.LR_MIN)
        print(f"Scheduler: warmup {warmup} → CosineAnnealingLR ({config.LR:.2e} → {config.LR_MIN:.2e} over {remaining} epochs)")
    else:
        main_scheduler = MultiStepLR(optimizer, milestones=config.LR_MILESTONES, gamma=config.LR_GAMMA)
        print(f"Scheduler: warmup {warmup} → MultiStepLR milestones={config.LR_MILESTONES} gamma={config.LR_GAMMA}")

    if warmup > 0:
        warmup_scheduler = LinearLR(
            optimizer, start_factor=config.WARMUP_START_FACTOR,
            end_factor=1.0, total_iters=warmup,
        )
        scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup])
        print(f"Warmup   : {warmup} epochs ({config.LR * config.WARMUP_START_FACTOR:.2e} → {config.LR:.2e})")
    else:
        scheduler = main_scheduler

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    best_miou          = 0.0
    early_stop_counter = 0

    # ── training loop ─────────────────────────────────────────────────────────
    header = (
        f"{'Epoch':>5}  {'train_loss':>10}  {'train_miou':>10}  {'train_acc':>9}  "
        f"{'val_loss':>8}  {'val_miou':>8}  {'val_acc':>7}"
    )
    print(header)
    print("-" * len(header))

    for epoch in range(1, config.EPOCHS + 1):
        train_loss, train_miou, train_acc = train_one_epoch(
            model, train_dl, optimizer, criterion, device,
            config.NUM_CLASSES, config.IGNORE_INDEX, config.AUX_LOSS_WEIGHT,
        )
        val_loss, val_miou, val_acc = validate(
            model, val_dl, criterion, device, config.NUM_CLASSES, config.IGNORE_INDEX,
        )
        scheduler.step()

        print(
            f"{epoch:>5}  {train_loss:>10.4f}  {train_miou:>9.2f}%  {train_acc:>8.2f}%  "
            f"{val_loss:>8.4f}  {val_miou:>7.2f}%  {val_acc:>6.2f}%"
        )

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, "best.pth"))
            print(f"  → best.pth  (val mIoU {best_miou:.2f}%)")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            print(f"  no improvement {early_stop_counter}/{config.PATIENCE}")
            if config.PATIENCE > 0 and early_stop_counter >= config.PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

        if config.SAVE_EVERY > 0 and epoch % config.SAVE_EVERY == 0:
            path = os.path.join(config.OUTPUT_DIR, f"epoch_{epoch:03d}.pth")
            torch.save(model.state_dict(), path)
            print(f"  → saved {path}")

        torch.cuda.empty_cache()
        gc.collect()

    torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, "last.pth"))
    print(f"\nDone.  Best Val mIoU = {best_miou:.2f}%")
    print(f"Checkpoints saved to: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
