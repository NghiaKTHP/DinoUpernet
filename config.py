# ── paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = r"D:\Nghia\Python-Workspace\DinoSegmentation\ConvertedDataset"
OUTPUT_DIR = r"D:\Nghia\Python-Workspace\DinoSegmentation\checkpoints"

# ── training ──────────────────────────────────────────────────────────────────
IMAGE_SIZE  = 336
BATCH_SIZE  = 8
EPOCHS      = 100
LR          = 1e-3
SEED        = 42
SAVE_EVERY  = 0          # save checkpoint every N epochs (0 = only best + last)
NUM_WORKERS = 0          # set to 0 on Windows if DataLoader hangs

# ── backbone ─────────────────────────────────────────────────────────────────
# "small" / "dinov2_vits14" :  384-dim,  22M params  — layers [2,5,8,11]
# "base"  / "dinov2_vitb14" :  768-dim,  86M params  — layers [2,5,8,11]
# "large" / "dinov2_vitl14" : 1024-dim, 307M params  — layers [5,11,17,23]
# "giant" / "dinov2_vitg14" : 1536-dim, 632M params  — layers [9,19,29,39]
BACKBONE_SIZE = "dinov2_vits14"

# ── model ─────────────────────────────────────────────────────────────────────
DECODER_CHANNELS = 512
DROPOUT          = 0.1
POOL_SCALES      = (1, 2, 3, 6)

# ── loss ──────────────────────────────────────────────────────────────────────
IGNORE_INDEX    = 255    # pixels with this label are ignored in loss + metrics
AUX_LOSS_WEIGHT = 0.4   # weight for auxiliary head loss (paper default)

# ── data ──────────────────────────────────────────────────────────────────────
# Set True for ADE20K: shifts class labels -1 (class 1-150 → 0-149, pixel 0 → 255=ignore)
REDUCE_ZERO_LABEL = False

# ── early stopping ───────────────────────────────────────────────────────────
PATIENCE = 15   # 0 = disabled

# ── LR warmup ────────────────────────────────────────────────────────────────
WARMUP_EPOCHS       = 10
WARMUP_START_FACTOR = 0.01   # LR starts at LR * factor, rises to LR over warmup epochs

# ── LR scheduler (runs after warmup) ─────────────────────────────────────────
SCHEDULER     = "cosine"
LR_MIN        = 1e-6
LR_MILESTONES = [50]
LR_GAMMA      = 0.1

# ── classes ───────────────────────────────────────────────────────────────────
id2label = {0: "background", 1: "Laser", 2: "Metal", 3: "Point"}
label2id = {v: k for k, v in id2label.items()}
NUM_CLASSES = len(id2label)
FG_CLASSES  = list(range(1, NUM_CLASSES))

def _make_colors(n: int) -> dict[int, tuple[int, int, int]]:
    import colorsys
    colors = {0: (0, 0, 0)}
    for i in range(1, n):
        hue = (i - 1) / max(n - 1, 1)
        r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
        colors[i] = (int(r * 255), int(g * 255), int(b * 255))
    return colors

id2color: dict[int, tuple[int, int, int]] = _make_colors(NUM_CLASSES)

# ── normalisation (ImageNet) ──────────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ── augmentation (train only) — mmseg DINOv2 style ───────────────────────────
AUG_HFLIP_P             = 0.5
AUG_COLOR_JITTER_P      = 0.5
AUG_BRIGHTNESS_FACTOR   = (0.8, 1.2)
AUG_CONTRAST_FACTOR     = (0.8, 1.2)
AUG_SATURATION_FACTOR   = (0.8, 1.2)
AUG_HUE_FACTOR          = (-0.1, 0.1)
AUG_GAUSSIAN_BLUR_LIMIT = 3
AUG_GAUSSIAN_BLUR_P     = 0.1
