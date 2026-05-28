"""
Segmentation metrics based on confusion matrix: mIoU and pixel accuracy.
Pixels with label == ignore_index are excluded from all computations.
"""

import torch


class SegMetrics:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.hist = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def update(self, preds: torch.Tensor, labels: torch.Tensor):
        mask = labels != self.ignore_index
        p = preds[mask].cpu()
        l = labels[mask].cpu()
        self.hist += torch.bincount(
            l * self.num_classes + p, minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

    def miou(self) -> float:
        inter = self.hist.diag().float()
        union = (self.hist.sum(1) + self.hist.sum(0) - self.hist.diag()).float()
        valid = union > 0
        return (inter[valid] / union[valid]).mean().item() * 100.0 if valid.any() else 0.0

    def pixel_acc(self) -> float:
        return (self.hist.diag().sum() / self.hist.sum().clamp(min=1)).item() * 100.0
