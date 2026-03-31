"""
infer.py – Inference pipeline with GPU-aware FPS measurement.

v2.0 improvements:
  • Auto-detects CUDA — runs on GPU if available, CPU otherwise
  • Correct GPU FPS: torch.cuda.synchronize() before timing
  • Reports GPU vs CPU latency separately
  • Uses DeeperUNet (backward-compatible via SmallUNet alias)

Usage:
    # Single image inference + FPS
    python infer.py --image path/to/cam_front.jpg

    # Batch evaluation on dataset
    python infer.py --dataset_mode --dataroot ../

    # Force CPU even if GPU is present (deployment test)
    python infer.py --image path.jpg --device cpu
"""

import os
import sys
import time
import argparse
import pathlib

import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from models.unet import DeeperUNet, count_parameters
from utils import save_prediction_figure, overlay_mask_on_image, load_checkpoint
from dataset import IMG_H, IMG_W, MEAN, STD, collect_samples, _heuristic_mask
from utils import compute_miou, compute_pixel_accuracy


# ─────────────────────────────────────────────
#  ARGUMENT PARSING
# ─────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser(description="DrivableNet-RT v2.0 – Inference + FPS")
    p.add_argument("--checkpoint",    type=str,   default="checkpoints/best_model.pth")
    p.add_argument("--image",         type=str,   default="",
                   help="Single image path for inference")
    p.add_argument("--dataset_mode",  action="store_true",
                   help="Evaluate on all validation images from the dataset")
    p.add_argument("--dataroot",      type=str,   default="../")
    p.add_argument("--version",       type=str,   default="v1.0-mini")
    p.add_argument("--output_dir",    type=str,   default="outputs/")
    p.add_argument("--fps_runs",      type=int,   default=50,
                   help="Number of timed runs for FPS benchmark")
    p.add_argument("--threshold",     type=float, default=0.5)
    p.add_argument("--max_vis",       type=int,   default=10)
    p.add_argument("--device",        type=str,   default="",
                   help="Force device ('cuda' or 'cpu'); auto-detected if empty")
    p.add_argument("--base_ch",       type=int,   default=32,
                   help="Must match the base_ch used during training")
    return p.parse_args()


# ─────────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────────

_normalize = T.Normalize(mean=MEAN, std=STD)
_to_tensor = T.ToTensor()


def preprocess_image(image_path: str) -> tuple[torch.Tensor, np.ndarray]:
    """
    Load, resize, and normalise an image.

    Returns:
        tensor  – (1, 3, H, W) float32 — ready for model
        orig_np – (H, W, 3)   uint8   — for visualisation
    """
    img         = Image.open(image_path).convert("RGB")
    img_resized = img.resize((IMG_W, IMG_H), Image.BILINEAR)
    orig_np     = np.array(img_resized)
    tensor      = _normalize(_to_tensor(img_resized)).unsqueeze(0)  # (1, 3, H, W)
    return tensor, orig_np


# ─────────────────────────────────────────────
#  MODEL LOADING
# ─────────────────────────────────────────────

def load_model(checkpoint_path: str, base_ch: int = 32, device: str = "cpu") -> DeeperUNet:
    """Load DeeperUNet from checkpoint (or return randomly initialised model)."""
    model = DeeperUNet(in_channels=3, base_ch=base_ch)
    if os.path.exists(checkpoint_path):
        load_checkpoint(checkpoint_path, model, device=device)
    else:
        print(
            f"\n  [warning] Checkpoint not found: {checkpoint_path}\n"
            "            Running with random weights (pipeline test only)."
        )
    model.to(device)
    model.eval()
    return model


# ─────────────────────────────────────────────
#  SINGLE IMAGE INFERENCE
# ─────────────────────────────────────────────

@torch.no_grad()
def predict(
    model: DeeperUNet,
    tensor: torch.Tensor,
    device,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run model forward pass and return probability map + binary mask.

    Args:
        model     – DeeperUNet in eval mode
        tensor    – (1, 3, H, W) preprocessed input
        device    – torch device
        threshold – sigmoid threshold

    Returns:
        prob_map – (H, W) float32 [0, 1]
        bin_mask – (H, W) uint8   {0, 1}
    """
    tensor = tensor.to(device)
    logits = model(tensor)
    prob   = torch.sigmoid(logits).squeeze().cpu().numpy()
    binary = (prob > threshold).astype(np.uint8)
    return prob, binary


# ─────────────────────────────────────────────
#  FPS BENCHMARK
# ─────────────────────────────────────────────

@torch.no_grad()
def measure_fps(
    model: DeeperUNet,
    tensor: torch.Tensor,
    device,
    n_warmup: int = 10,
    n_runs: int = 50,
) -> float:
    """
    Accurate FPS measurement for either CPU or GPU.

    GPU note: torch.cuda.synchronize() is called before starting and
    stopping the timer to ensure async CUDA ops are fully complete.
    Without this, GPU timing would be misleadingly optimistic.
    """
    tensor = tensor.to(device)
    is_gpu = (device.type == "cuda") if isinstance(device, torch.device) else ("cuda" in str(device))

    print(f"\n  Benchmarking FPS on {device} …")
    print(f"    Warmup: {n_warmup}  |  Timed: {n_runs}")

    # Warmup
    for _ in range(n_warmup):
        _ = model(tensor)
    if is_gpu:
        torch.cuda.synchronize()

    # Timed runs
    if is_gpu:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = model(tensor)
    if is_gpu:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    fps          = n_runs / elapsed
    ms_per_frame = elapsed / n_runs * 1000

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  Inference Performance ({device})          ")
    print(f"  │  Resolution  : {IMG_H} × {IMG_W}              │")
    print(f"  │  Avg latency : {ms_per_frame:7.2f} ms / frame    │")
    print(f"  │  FPS         : {fps:7.1f} frames / sec     │")
    print(f"  └─────────────────────────────────────────┘")

    return fps


# ─────────────────────────────────────────────
#  MAIN MODES
# ─────────────────────────────────────────────

def run_single_image(args, device):
    print(f"\nRunning inference on: {args.image}")

    model  = load_model(args.checkpoint, base_ch=args.base_ch, device=str(device))
    params = count_parameters(model)
    print(f"Model parameters: {params:,}")

    tensor, orig_np = preprocess_image(args.image)

    # Single prediction
    prob_map, bin_mask = predict(model, tensor, device, threshold=args.threshold)

    # FPS benchmark
    fps = measure_fps(model, tensor, device, n_warmup=10, n_runs=args.fps_runs)

    # Save outputs
    os.makedirs(args.output_dir, exist_ok=True)
    base_name = pathlib.Path(args.image).stem

    import matplotlib.pyplot as plt

    # Probability heatmap
    plt.figure(figsize=(6, 3))
    plt.imshow(prob_map, cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(label="Drivable probability")
    plt.title("Drivable Area Probability Map")
    plt.axis("off")
    prob_path = os.path.join(args.output_dir, f"{base_name}_prob.png")
    plt.savefig(prob_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Probability map → {prob_path}")

    # Overlay mask on image
    overlay     = overlay_mask_on_image(orig_np, bin_mask, alpha=0.45, color=(0, 220, 100))
    overlay_pil = Image.fromarray(overlay)
    overlay_path = os.path.join(args.output_dir, f"{base_name}_overlay.png")
    overlay_pil.save(overlay_path)
    print(f"  Overlay image  → {overlay_path}")

    # Side-by-side comparison
    gt_dummy = _heuristic_mask(IMG_H, IMG_W)
    fig_path  = os.path.join(args.output_dir, f"{base_name}_comparison.png")
    save_prediction_figure(
        orig_np, gt_dummy, bin_mask, fig_path,
        title=f"Drivable Space Segmentation  |  FPS={fps:.1f} on {device}",
    )


def run_dataset_mode(args, device):
    print(f"\nDataset-mode evaluation on: {args.dataroot}")

    model = load_model(args.checkpoint, base_ch=args.base_ch, device=str(device))
    os.makedirs(args.output_dir, exist_ok=True)

    records  = collect_samples(args.dataroot, args.version)
    import random
    random.seed(42)
    random.shuffle(records)
    n_val      = max(1, int(len(records) * 0.2))
    val_records = records[:n_val]

    print(f"  Evaluating {len(val_records)} val images …\n")

    all_miou, all_acc, timing = [], [], []

    for i, rec in enumerate(val_records):
        tensor, orig_np = preprocess_image(rec["image_path"])
        tensor_dev      = tensor.to(device)

        # Timed prediction (GPU-accurate)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(tensor_dev)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timing.append(time.perf_counter() - t0)

        prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()
        bin_mask = (prob_map > args.threshold).astype(np.uint8)

        # Metrics vs heuristic GT
        gt         = _heuristic_mask(IMG_H, IMG_W)
        gt_tensor  = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0)
        pred_logit = torch.logit(
            torch.from_numpy(prob_map).unsqueeze(0).unsqueeze(0).clamp(1e-4, 1 - 1e-4)
        )
        all_miou.append(compute_miou(pred_logit, gt_tensor))
        all_acc.append(compute_pixel_accuracy(pred_logit, gt_tensor))

        if i < args.max_vis:
            base     = pathlib.Path(rec["image_path"]).stem
            fig_path = os.path.join(args.output_dir, f"{i:03d}_{base}.png")
            save_prediction_figure(
                orig_np, gt, bin_mask, fig_path,
                title=f"mIoU={all_miou[-1]:.3f}  acc={all_acc[-1]:.3f}",
            )

    mean_fps = 1.0 / float(np.mean(timing))
    print()
    print("=" * 55)
    print(f"  RESULTS  (device: {device})")
    print("=" * 55)
    print(f"  Samples evaluated : {len(val_records)}")
    print(f"  Mean mIoU         : {float(np.mean(all_miou)):.4f}")
    print(f"  Mean Pixel Acc    : {float(np.mean(all_acc)):.4f}")
    print(f"  Avg FPS           : {mean_fps:.1f}")
    print("=" * 55)

    # Formal FPS benchmark on first image
    sample_tensor, _ = preprocess_image(val_records[0]["image_path"])
    measure_fps(model, sample_tensor, device, n_warmup=5, n_runs=args.fps_runs)


def main():
    args = get_args()

    # Resolve device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"  Using device: {device}")

    if args.dataset_mode:
        run_dataset_mode(args, device)
    elif args.image:
        run_single_image(args, device)
    else:
        print("Please specify --image <path> or --dataset_mode")
        print("Examples:")
        print("  python infer.py --image path/to/cam_front.jpg")
        print("  python infer.py --dataset_mode --dataroot ../")


if __name__ == "__main__":
    main()
