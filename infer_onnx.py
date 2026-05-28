"""
ONNX inference — single image hoặc toàn bộ folder.

Không cần PyTorch hay DINOv2 backbone khi chạy; chỉ cần onnxruntime + opencv.

Usage — single image:
    python infer_onnx.py image.jpg
    python infer_onnx.py image.jpg --model model.onnx --out result.png

Usage — folder:
    python infer_onnx.py path/to/images/
    python infer_onnx.py path/to/images/ --model model.onnx --out InferenceOutput --batch 4
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    print("[ERROR] onnxruntime not installed.\n"
          "  CPU : pip install onnxruntime\n"
          "  GPU : pip install onnxruntime-gpu")
    sys.exit(1)

import config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ImageNet normalisation constants (must match training)
_MEAN = np.array(config.MEAN, dtype=np.float32)   # [0.485, 0.456, 0.406]
_STD  = np.array(config.STD,  dtype=np.float32)   # [0.229, 0.224, 0.225]


# ── tiền xử lý (preprocessing) ───────────────────────────────────────────────

def preprocess(bgr_img: np.ndarray, image_size: int) -> np.ndarray:
    """
    BGR uint8 (H, W, 3)  →  float32 NCHW (1, 3, image_size, image_size)

    Các bước:
      1. BGR → RGB
      2. Resize về image_size × image_size (bilinear)
      3. Normalize theo ImageNet: pixel/255, rồi (x - mean) / std
      4. HWC → CHW → thêm batch dim
    """
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = rgb.astype(np.float32) / 255.0          # [0, 1]
    rgb = (rgb - _MEAN) / _STD                    # normalize
    chw = rgb.transpose(2, 0, 1)                  # HWC → CHW
    return chw[np.newaxis]                         # (1, 3, H, W)


def preprocess_batch(bgr_imgs: list[np.ndarray], image_size: int) -> np.ndarray:
    """
    Danh sách BGR images → float32 NCHW (B, 3, image_size, image_size)
    """
    return np.concatenate([preprocess(img, image_size) for img in bgr_imgs], axis=0)


# ── hậu xử lý (postprocessing) ───────────────────────────────────────────────

def postprocess(logits: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """
    Logits (1, num_classes, H, W)  →  class-index mask (orig_h, orig_w) uint8

    Các bước:
      1. argmax theo axis=1 → (1, H, W)
      2. Squeeze → (H, W)
      3. Resize về kích thước ảnh gốc bằng INTER_NEAREST (giữ nhãn nguyên)
    """
    pred = logits.argmax(axis=1).squeeze(0).astype(np.uint8)   # (H, W)
    if pred.shape != (orig_h, orig_w):
        pred = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return pred


def colorize(pred: np.ndarray) -> np.ndarray:
    """Class-index mask (H, W) → RGB color image (H, W, 3) uint8."""
    color = np.zeros((*pred.shape, 3), dtype=np.uint8)
    for label_id, rgb in config.id2color.items():
        color[pred == label_id] = rgb
    return color


def overlay_mask(original_rgb: np.ndarray, color_mask: np.ndarray,
                 alpha: float = 0.5) -> np.ndarray:
    """50/50 blend giữa ảnh gốc và color mask."""
    return (original_rgb * (1 - alpha) + color_mask * alpha).astype(np.uint8)


# ── ONNX session ──────────────────────────────────────────────────────────────

def create_session(model_path: str) -> tuple[ort.InferenceSession, str, int]:
    """
    Tạo OnnxRuntime session.

    Returns:
        session    : InferenceSession
        input_name : tên input node
        image_size : spatial size đọc từ model metadata (None nếu dynamic)
    """
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(model_path, providers=providers)
    input_name = sess.get_inputs()[0].name

    # Đọc image_size từ shape model (có thể None nếu dynamic)
    input_shape = sess.get_inputs()[0].shape   # e.g. [1, 3, 336, 336] or [batch, 3, H, W]
    model_size = None
    if isinstance(input_shape[2], int):
        model_size = input_shape[2]

    ep = sess.get_providers()[0]
    print(f"ONNX model  : {model_path}")
    print(f"Provider    : {ep}")
    print(f"Input name  : {input_name}")
    print(f"Input shape : {input_shape}")

    return sess, input_name, model_size


# ── inference helpers ─────────────────────────────────────────────────────────

def infer_one(sess: ort.InferenceSession, input_name: str,
              img_path: str, image_size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Inference một ảnh.

    Returns:
        original_rgb : (H, W, 3) uint8
        pred         : (H, W)    uint8 class indices (original resolution)
    """
    bgr = cv2.imread(img_path)
    if bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")

    orig_h, orig_w = bgr.shape[:2]
    inp = preprocess(bgr, image_size)                              # (1, 3, H, W)
    logits = sess.run(None, {input_name: inp})[0]                  # (1, C, H, W)
    pred = postprocess(logits, orig_h, orig_w)

    original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return original_rgb, pred


def infer_batch(sess: ort.InferenceSession, input_name: str,
                img_paths: list[str], image_size: int,
                batch_size: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Inference theo batch.

    Returns:
        list of (original_rgb, pred) cho mỗi ảnh
    """
    results = []
    for start in range(0, len(img_paths), batch_size):
        chunk = img_paths[start: start + batch_size]
        bgrs  = [cv2.imread(p) for p in chunk]

        orig_sizes = [(b.shape[:2]) for b in bgrs]               # list of (H, W)
        inp = preprocess_batch(bgrs, image_size)                   # (B, 3, H, W)
        logits = sess.run(None, {input_name: inp})[0]              # (B, C, H, W)

        for i, (orig_h, orig_w) in enumerate(orig_sizes):
            pred = postprocess(logits[i: i + 1], orig_h, orig_w)
            rgb  = cv2.cvtColor(bgrs[i], cv2.COLOR_BGR2RGB)
            results.append((rgb, pred))

    return results


# ── visualisation ─────────────────────────────────────────────────────────────

def save_figure(original_rgb: np.ndarray, color_mask: np.ndarray,
                pred: np.ndarray, out_path: str, title: str):
    ov = overlay_mask(original_rgb, color_mask)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_rgb); axes[0].set_title("Image");      axes[0].axis("off")
    axes[1].imshow(color_mask);   axes[1].set_title("Prediction"); axes[1].axis("off")
    axes[2].imshow(ov);           axes[2].set_title("Overlay");    axes[2].axis("off")

    unique_ids = np.unique(pred)
    labels = "  ".join(
        f"[{config.id2label[i]}]" for i in unique_ids if i in config.id2label
    )
    fig.suptitle(f"{title}  —  {labels}", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def show_figure(original_rgb: np.ndarray, color_mask: np.ndarray,
                pred: np.ndarray, title: str):
    ov = overlay_mask(original_rgb, color_mask)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_rgb); axes[0].set_title("Image");      axes[0].axis("off")
    axes[1].imshow(color_mask);   axes[1].set_title("Prediction"); axes[1].axis("off")
    axes[2].imshow(ov);           axes[2].set_title("Overlay");    axes[2].axis("off")

    unique_ids = np.unique(pred)
    labels = "  ".join(
        f"[{config.id2label[i]}]" for i in unique_ids if i in config.id2label
    )
    fig.suptitle(f"{title}  —  {labels}", fontsize=9)
    plt.tight_layout()
    plt.show()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ONNX inference — DINOv2 segmentation")
    parser.add_argument("input",
                        help="Đường dẫn đến ảnh (.jpg/.png/...) hoặc folder chứa ảnh")
    parser.add_argument("--model",      default="model.onnx",
                        help="File ONNX (default: model.onnx)")
    parser.add_argument("--image-size", type=int, default=None,
                        help=f"Kích thước resize (default: đọc từ model, fallback {config.IMAGE_SIZE})")
    parser.add_argument("--out",        default=None,
                        help="File output (single image) hoặc folder output (folder mode)")
    parser.add_argument("--batch",      type=int, default=4,
                        help="Batch size cho folder mode (default: 4)")
    parser.add_argument("--alpha",      type=float, default=0.5,
                        help="Độ trong suốt overlay [0-1] (default: 0.5)")
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"[ERROR] ONNX model không tìm thấy: {args.model}", file=sys.stderr)
        sys.exit(1)

    sess, input_name, model_size = create_session(args.model)

    # Xác định image_size theo thứ tự ưu tiên: CLI arg > model metadata > config
    image_size = args.image_size or model_size or config.IMAGE_SIZE
    print(f"Image size  : {image_size}×{image_size}\n")

    input_path = Path(args.input)

    # ── Single image mode ─────────────────────────────────────────────────────
    if input_path.is_file():
        t0 = time.perf_counter()
        original_rgb, pred = infer_one(sess, input_name, str(input_path), image_size)
        elapsed = (time.perf_counter() - t0) * 1000

        color_mask = colorize(pred)
        unique_ids = np.unique(pred)
        labels = ", ".join(config.id2label.get(i, str(i)) for i in unique_ids)
        print(f"Classes  : {labels}")
        print(f"Elapsed  : {elapsed:.1f} ms")

        if args.out:
            save_figure(original_rgb, color_mask, pred, args.out, input_path.name)
            print(f"Saved    → {args.out}")
        else:
            show_figure(original_rgb, color_mask, pred, input_path.name)

    # ── Folder mode ───────────────────────────────────────────────────────────
    elif input_path.is_dir():
        img_paths = sorted(
            str(p) for p in input_path.iterdir()
            if p.suffix.lower() in IMG_EXTS
        )
        if not img_paths:
            print(f"[ERROR] Không tìm thấy ảnh trong: {input_path}", file=sys.stderr)
            sys.exit(1)

        out_dir = Path(args.out) if args.out else Path("InferenceOutput_ONNX")
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Images   : {len(img_paths)}")
        print(f"Output   : {out_dir}\n")

        t0 = time.perf_counter()
        results = infer_batch(sess, input_name, img_paths, image_size, args.batch)
        elapsed = (time.perf_counter() - t0) * 1000

        for (original_rgb, pred), img_path in zip(results, img_paths):
            color_mask = colorize(pred)
            stem = Path(img_path).stem
            out_path = str(out_dir / f"{stem}.png")
            save_figure(original_rgb, color_mask, pred, out_path, stem)

        avg = elapsed / len(img_paths)
        print(f"Done. {len(img_paths)} ảnh — tổng {elapsed:.0f} ms "
              f"(~{avg:.1f} ms/ảnh) → {out_dir}/")

    else:
        print(f"[ERROR] Không tìm thấy: {args.input}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
