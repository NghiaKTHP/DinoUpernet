"""
Convert DINOv2Segmentation model sang ONNX với error handling tốt hơn.

Model được export với fixed input shape — không có dynamic axes.

Usage:
    python convert_to_onnx.py
    python convert_to_onnx.py --weights checkpoints/best.pth --out model.onnx
    python convert_to_onnx.py --weights checkpoints/best.pth --out model.onnx --image-size 336 --opset 17 --verify --simplify
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import config
from model import DINOv2Segmentation


def get_args():
    parser = argparse.ArgumentParser(description="Convert DINOv2Segmentation to ONNX")
    parser.add_argument("--weights",    default="checkpoints/last.pth",
                        help="Path to .pth checkpoint (default: checkpoints/best.pth)")
    parser.add_argument("--out",        default="model.onnx",
                        help="Output ONNX file path (default: model.onnx)")
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE,
                        help=f"Input spatial size — must be multiple of 14 (default: {config.IMAGE_SIZE})")
    parser.add_argument("--opset",      type=int, default=17,
                        help="ONNX opset version (default: 17, recommended: 17-18)")
    parser.add_argument("--verify",     action="store_true",
                        help="Verify ONNX output vs PyTorch after export")
    parser.add_argument("--simplify",   action="store_true",
                        help="Simplify ONNX model after export (requires onnx-simplifier)")
    parser.add_argument("--verbose",    action="store_true",
                        help="Enable verbose ONNX export logging")
    return parser.parse_args()


# ── thin wrapper ──────────────────────────────────────────────────────────────

class SegmentationONNXWrapper(nn.Module):
    """
    Wraps DINOv2Segmentation để ONNX tracing ra single tensor output.
    """

    def __init__(self, model: DINOv2Segmentation):
        super().__init__()
        self.model = model
        self.model.eval()
        for m in self.model.modules():
            m.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ── helpers ───────────────────────────────────────────────────────────────────

def _check_image_size(size: int):
    patch = 14
    if size % patch != 0:
        suggestion = round(size / patch) * patch
        print(f"[WARN] image-size={size} không chia hết cho patch_size={patch}. "
              f"Nên dùng {suggestion}.")


def _load_model(weights: str, device: str) -> DINOv2Segmentation:
    print(f"Loading weights : {weights}")
    model = DINOv2Segmentation().to(device)
    state = torch.load(weights, map_location=device, weights_only=False)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]

    model.load_state_dict(state)
    model.eval()

    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.BatchNorm2d)):
            m.eval()

    return model


def _verify_pytorch_vs_onnx(wrapper: nn.Module, onnx_path: str,
                             dummy: torch.Tensor, tolerance: float = 1e-4):
    try:
        import onnxruntime as ort
    except ImportError:
        print("[SKIP] onnxruntime not installed — skipping verification.")
        print("  Install: pip install onnxruntime  (or onnxruntime-gpu)")
        return

    print("\n" + "=" * 60)
    print("VERIFICATION: PyTorch vs ONNX")
    print("=" * 60)

    with torch.no_grad():
        torch_out = wrapper(dummy).cpu().numpy()

    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")

    sess = ort.InferenceSession(onnx_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    onnx_out = sess.run(None, {input_name: dummy.cpu().numpy()})[0]

    diff = np.abs(torch_out - onnx_out)
    max_diff  = diff.max()
    mean_diff = diff.mean()

    torch_pred = torch_out.argmax(axis=1)
    onnx_pred  = onnx_out.argmax(axis=1)
    mismatch   = (torch_pred != onnx_pred).sum()
    total      = torch_pred.size

    print(f"PyTorch output shape : {torch_out.shape}")
    print(f"ONNX    output shape : {onnx_out.shape}")
    print(f"\nNumerical diff  — max: {max_diff:.2e}  mean: {mean_diff:.2e}")
    print(f"Argmax mismatch — {mismatch} / {total} pixels ({100*mismatch/total:.2f}%)")

    passed = max_diff < tolerance and mismatch == 0
    if passed:
        print(f"\n[PASS] Verification passed (tolerance={tolerance:.0e})")
    else:
        print(f"\n[FAIL] Verification failed")
        if max_diff >= tolerance:
            print(f"  Numerical diff {max_diff:.2e} > tolerance {tolerance:.0e}")
        if mismatch > 0:
            print(f"  {mismatch} pixels predict differently")
    print("=" * 60 + "\n")


def _simplify_onnx(onnx_path: str):
    try:
        import onnx
        from onnxsim import simplify
    except ImportError:
        print("[SKIP] onnx-simplifier not installed.")
        print("  Install: pip install onnx-simplifier")
        return

    print("Simplifying ONNX model...")
    model_onnx = onnx.load(onnx_path)

    try:
        model_simp, check = simplify(
            model_onnx,
            check_n=3,
            perform_optimization=True,
            skip_fuse_bn=False,
        )

        if check:
            backup = onnx_path.replace(".onnx", "_original.onnx")
            Path(onnx_path).rename(backup)
            onnx.save(model_simp, onnx_path)

            orig_mb = Path(backup).stat().st_size / 1024 / 1024
            simp_mb = Path(onnx_path).stat().st_size / 1024 / 1024
            print(f"[OK] Simplified: {orig_mb:.1f} MB → {simp_mb:.1f} MB "
                  f"({100*(1-simp_mb/orig_mb):+.1f}%)")
            print(f"     Original backup: {backup}")
        else:
            print("[FAIL] Simplification check failed, keeping original")

    except Exception as e:
        print(f"[ERROR] Simplification error: {e}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = get_args()

    _check_image_size(args.image_size)

    if not Path(args.weights).exists():
        print(f"[ERROR] Weights file not found: {args.weights}", file=sys.stderr)
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Fixed input shape — batch=1, không dynamic
    B, C, H, W = 1, 3, args.image_size, args.image_size

    print("=" * 60)
    print("ONNX EXPORT")
    print("=" * 60)
    print(f"Device       : {device}")
    print(f"Input shape  : ({B}, {C}, {H}, {W})  [fixed]")
    print(f"Output shape : ({B}, {config.NUM_CLASSES}, {H}, {W})  [fixed]")
    print(f"Opset        : {args.opset}")
    print(f"Output file  : {args.out}")
    print("=" * 60 + "\n")

    model   = _load_model(args.weights, device)
    wrapper = SegmentationONNXWrapper(model)
    wrapper.eval()

    # Dùng randn để test tốt hơn zeros (tránh degenerate activations)
    dummy = torch.randn(B, C, H, W, dtype=torch.float32, device=device)

    print("Exporting... (TracerWarnings từ DINOv2 là bình thường)")
    if not args.verbose:

        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy,
                args.out,
                opset_version=args.opset,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes=None,          # fixed shape — không dynamic
                do_constant_folding=True,
                export_params=True,
                verbose=args.verbose,
            )

    size_mb = Path(args.out).stat().st_size / 1024 / 1024
    print(f"[OK] Saved: {args.out}  ({size_mb:.1f} MB)\n")

    # Kiểm tra cấu trúc ONNX
    try:
        import onnx
        onnx.checker.check_model(onnx.load(args.out))
        print("[OK] ONNX model structure is valid\n")
    except ImportError:
        print("[SKIP] onnx package not installed, skipping model check\n")
    except Exception as e:
        print(f"[WARN] ONNX model check: {e}\n")

    if args.verify:
        _verify_pytorch_vs_onnx(wrapper, args.out, dummy, tolerance=1e-4)

    if args.simplify:
        _simplify_onnx(args.out)

    print("[DONE] Export complete!")
    print(f"  Input  : (1, 3, {H}, {W})")
    print(f"  Output : (1, {config.NUM_CLASSES}, {H}, {W})")


if __name__ == "__main__":
    main()
