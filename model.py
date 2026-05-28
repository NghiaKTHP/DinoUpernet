import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CLASSES, BACKBONE_SIZE, DECODER_CHANNELS, DROPOUT, POOL_SCALES

_BACKBONE_CFGS = {
    "small":         ("dinov2_vits14", 384,  [2, 5, 8, 11],   [4.0, 2.0, 1.0, 0.5]),
    "dinov2_vits14": ("dinov2_vits14", 384,  [2, 5, 8, 11],   [4.0, 2.0, 1.0, 0.5]),
    "base":          ("dinov2_vitb14", 768,  [2, 5, 8, 11],   [4.0, 2.0, 1.0, 0.5]),
    "dinov2_vitb14": ("dinov2_vitb14", 768,  [2, 5, 8, 11],   [4.0, 2.0, 1.0, 0.5]),
    "large":         ("dinov2_vitl14", 1024, [5, 11, 17, 23], [4.0, 2.0, 1.0, 0.5]),
    "dinov2_vitl14": ("dinov2_vitl14", 1024, [5, 11, 17, 23], [4.0, 2.0, 1.0, 0.5]),
    "giant":         ("dinov2_vitg14", 1536, [9, 19, 29, 39], [4.0, 2.0, 1.0, 0.5]),
    "dinov2_vitg14": ("dinov2_vitg14", 1536, [9, 19, 29, 39], [4.0, 2.0, 1.0, 0.5]),
}

assert BACKBONE_SIZE in _BACKBONE_CFGS, (
    f"BACKBONE_SIZE='{BACKBONE_SIZE}' is not valid. "
    f"Choose one of: {list(_BACKBONE_CFGS.keys())}"
)
_BACKBONE_NAME, _BACKBONE_DIM, _LAYER_INDICES, _SCALE_FACTORS = _BACKBONE_CFGS[BACKBONE_SIZE]


# ── PPM ───────────────────────────────────────────────────────────────────────

class _PPM(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool_scales: tuple = (1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for scale in pool_scales
        ])
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels + out_channels * len(pool_scales), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        pooled = [
            F.interpolate(stage(x), size=(h, w), mode="bilinear", align_corners=False)
            for stage in self.stages
        ]
        return self.bottleneck(torch.cat([x] + pooled, dim=1))


# ── Feature2Pyramid ───────────────────────────────────────────────────────────

class _Feature2Pyramid(nn.Module):
    """
    Biến 4 ViT features cùng resolution (H/14) thành multi-scale pyramid.
    Rescales theo mmseg DINOv2 config:
        4.0 → ConvTranspose ×2 twice (BN+GELU ở giữa)
        2.0 → ConvTranspose ×1
        1.0 → Identity
        0.5 → MaxPool2d(2)
    """
    def __init__(self, embed_dim: int, rescales=(4.0, 2.0, 1.0, 0.5)):
        super().__init__()
        self.ops = nn.ModuleList()
        for r in [float(r) for r in rescales]:
            if r == 4.0:
                op = nn.Sequential(
                    nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2),
                    nn.BatchNorm2d(embed_dim),
                    nn.GELU(),
                    nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2),
                )
            elif r == 2.0:
                op = nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2)
            elif r == 1.0:
                op = nn.Identity()
            elif r == 0.5:
                op = nn.MaxPool2d(kernel_size=2, stride=2)
            elif r == 0.25:
                op = nn.MaxPool2d(kernel_size=4, stride=4)
            else:
                raise ValueError(f"Unsupported rescale factor: {r}")
            self.ops.append(op)

    def forward(self, inputs):
        return tuple(op(x) for op, x in zip(self.ops, inputs))


# ── UPerHead ──────────────────────────────────────────────────────────────────

class _UPerHead(nn.Module):
    def __init__(self, in_channels: int = _BACKBONE_DIM, channels: int = DECODER_CHANNELS,
                 num_classes: int = NUM_CLASSES, pool_scales: tuple = POOL_SCALES,
                 dropout: float = DROPOUT):
        super().__init__()
        self.ppm = _PPM(in_channels, channels, pool_scales)
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            for _ in range(3)
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            for _ in range(3)
        ])
        self.head = nn.Sequential(
            nn.Conv2d(channels * 4, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, num_classes, 1),
        )

    def forward(self, features: tuple) -> torch.Tensor:
        f1, f2, f3, f4 = features
        ppm_out = self.ppm(f4)
        lat = [conv(f) for conv, f in zip(self.lateral_convs, [f1, f2, f3])]
        lat[2] = lat[2] + F.interpolate(ppm_out, size=lat[2].shape[2:], mode="bilinear", align_corners=False)
        lat[1] = lat[1] + F.interpolate(lat[2],  size=lat[1].shape[2:], mode="bilinear", align_corners=False)
        lat[0] = lat[0] + F.interpolate(lat[1],  size=lat[0].shape[2:], mode="bilinear", align_corners=False)
        fpn_outs = [conv(l) for conv, l in zip(self.fpn_convs, lat)]
        fpn_outs.append(ppm_out)
        ref = fpn_outs[0].shape[2:]
        fpn_outs = [F.interpolate(x, size=ref, mode="bilinear", align_corners=False) for x in fpn_outs]
        return self.head(torch.cat(fpn_outs, dim=1))


# ── AuxHead ───────────────────────────────────────────────────────────────────

class _AuxHead(nn.Module):
    def __init__(self, in_channels: int = _BACKBONE_DIM, channels: int = 256,
                 num_classes: int = NUM_CLASSES, dropout: float = DROPOUT):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ── Full model ────────────────────────────────────────────────────────────────

class DINOv2Segmentation(nn.Module):
    """
    Frozen DINOv2 backbone + Feature2Pyramid neck + UPerNet decode head + Aux head.
    Backbone is always frozen; only neck/decode_head/aux_head are trained.
    During training, forward returns (main_logits, aux_logits).
    During eval, forward returns main_logits only.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, decoder_channels: int = DECODER_CHANNELS,
                 dropout: float = DROPOUT, pool_scales: tuple = POOL_SCALES):
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", _BACKBONE_NAME, pretrained=True)
        self.layer_indices = _LAYER_INDICES

        self.neck = _Feature2Pyramid(embed_dim=_BACKBONE_DIM, rescales=_SCALE_FACTORS)
        self.decode_head = _UPerHead(
            in_channels=_BACKBONE_DIM, channels=decoder_channels,
            num_classes=num_classes, pool_scales=pool_scales, dropout=dropout,
        )
        self.aux_head = _AuxHead(
            in_channels=_BACKBONE_DIM,
            channels=max(decoder_channels // 2, 256),
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor):
        H, W = x.shape[2:]
        patch_size = self.backbone.patch_size
        pH, pW = H // patch_size, W // patch_size

        intermediate = self.backbone.get_intermediate_layers(
            x, n=self.layer_indices, return_class_token=False
        )

        features = []
        for feat in intermediate:
            B, _, D = feat.shape
            feat = feat.reshape(B, pH, pW, D).permute(0, 3, 1, 2).contiguous()
            features.append(feat)

        features = self.neck(features)

        main_logits = self.decode_head(features)
        main_logits = F.interpolate(main_logits, size=(H, W), mode="bilinear", align_corners=False)

        if self.training:
            # aux uses features[2] (scale=1.0, mid-depth features at H/14)
            aux_logits = self.aux_head(features[2])
            aux_logits = F.interpolate(aux_logits, size=(H, W), mode="bilinear", align_corners=False)
            return main_logits, aux_logits

        return main_logits
