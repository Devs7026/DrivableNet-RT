"""
infer.py – Inference pipeline with FPS measurement.

Usage:
    # Run on a single image
    python infer.py --image path/to/image.jpg

    # Run on all CAM_FRONT images in the dataset and visualize
    python infer.py --dataset_mode --dataroot ../

    # Measure FPS over N warmup + N measured runs
    python infer.py --image path/to/image.jpg --fps_runs 100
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
import torchvision.transforms.functional as TF

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from models.unet import SmallUNet, count_parameters
from utils import save_prediction_figure, overlay_mask_on_image, load_checkpoint
from dataset import IMG_H, IMG_W, MEAN, STD, collect_samples, _heuristic_mask


# ─────────────────────────────────────────────
#  ARGUMENT PARSING
# ─────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser(description="Inference + FPS measurement")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth",
                   help="Path to saved model checkpoint")
    p.add_argument("--image",      type=str, default="",
                   help="Single image path for inference")
    p.add_argument("--dataset_mode", action="store_true",
                   help="Run on validation images from the dataset")
    p.add_argument("--dataroot",   type=str, default="../",
                   help="nuScenes dataset root (used with --dataset_mode)")
    p.add_argument("--version",    type=str, default="v1.0-mini")
    p.add_argument("--output_dir", type=str, default="outputs/",
                   help="Directory for saving visualizations")
    p.add_argument("--fps_runs",   type=int, default=50,
                   help="Number of runs for FPS benchmarking")
    p.add_argument("--threshold",  type=float, default=0.5,
                   help="Sigmoid threshold for binary mask")
    p.add_argument("--max_vis",    type=int, default=10,
                   help="Max images to visualize in dataset_mode")
    return p.parse_args()


# ─────────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────────

_normalize = T.Normalize(mean=MEAN, std=STD)
_to_tensor = T.ToTensor()


def preprocess_image(image_path: str) -> tuple[torch.Tensor, np.ndarray]:
    """
    Load an image, resize to model input, and normalize.

    Returns:
        tensor  – (1, 3, H, W) float tensor ready for model
        orig_np – (H, W, 3) uint8 numpy array for visualization
    """
    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((IMG_W, IMG_H), Image.BILINEAR)
    orig_np = np.array(img_resized)                   # for visualization
    tensor  = _normalize(_to_tensor(img_resized)).unsqueeze(0)  # (1,3,H,W)
    return tensor, orig_np


# ─────────────────────────────────────────────
#  MODEL LOADING
# ─────────────────────────────────────────────

def load_model(checkpoint_path: str) -> SmallUNet:
    model = SmallUNet(in_channels=3, base_ch=16)
    if os.path.exists(checkpoint_path):
        _, _ = load_checkpoint(checkpoint_path, model)
    else:
        print(
            f"\n  [warning] Checkpoint not found: {checkpoint_path}\n"
            "            Running with random weights (for pipeline testing only)."
        )
    model.eval()
    return model


# ─────────────────────────────────────────────
#  SINGLE IMAGE INFERENCE
# ─────────────────────────────────────────────

@torch.no_grad()
def predict(
    model: SmallUNet,
    tensor: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run model forward pass and return probability map and binary mask.

    Args:
        model   – loaded SmallUNet (eval mode)
        tensor  – (1, 3, H, W) preprocessed input
        threshold – sigmoid threshold (default 0.5)

    Returns:
        prob_map  – (H, W) float32 [0, 1]
        bin_mask  – (H, W) uint8   {0, 1}
    """
    logits = model(tensor)                         # (1, 1, H, W)
    prob   = torch.sigmoid(logits).squeeze().numpy()  # (H, W)
    binary = (prob > threshold).astype(np.uint8)
    return prob, binary


# ─────────────────────────────────────────────
#  FPS BENCHMARK
# ─────────────────────────────────────────────

@torch.no_grad()
def measure_fps(
    model: SmallUNet,
    tensor: torch.Tensor,
    n_warmup: int = 10,
    n_runs: int = 50,
) -> float:
    """
    Measure average inference FPS on CPU.

    Args:
        model    – model in eval mode
        tensor   – a single preprocessed image tensor (1, 3, H, W)
        n_warmup – number of warmup runs (not counted)
        n_runs   – number of timed runs

    Returns:
        fps  – frames per second (float)
    """
    print(f"\n  Benchmarking FPS on CPU …")
    print(f"    Warmup runs : {n_warmup}")
    print(f"    Timed  runs : {n_runs}")

    # Warmup
    for _ in range(n_warmup):
        _ = model(tensor)

    # Timed runs
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = model(tensor)
    elapsed = time.perf_counter() - start

    fps = n_runs / elapsed
    ms_per_frame = elapsed / n_runs * 1000

    print(f"\n  ┌─────────────────────────────────────┐")
    print(f"  │  CPU Inference Performance          │")
    print(f"  │  Resolution : {IMG_H} × {IMG_W}           │")
    print(f"  │  Avg time   : {ms_per_frame:6.1f} ms / frame   │")
    print(f"  │  FPS        : {fps:6.1f} frames / sec    │")
    print(f"  └─────────────────────────────────────┘")

    return fps


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def run_single_image(args):
    """Inference on a single user-specified image."""
    print(f"\nRunning inference on: {args.image}")

    model  = load_model(args.checkpoint)
    params = count_parameters(model)
    print(f"Model parameters: {params:,}")

    tensor, orig_np = preprocess_image(args.image)

    # Single prediction
    prob_map, bin_mask = predict(model, tensor, threshold=args.threshold)

    # FPS measurement
    fps = measure_fps(model, tensor, n_warmup=10, n_runs=args.fps_runs)

    # Save outputs
    os.makedirs(args.output_dir, exist_ok=True)
    base_name = pathlib.Path(args.image).stem

    # Probability heatmap
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 3))
    plt.imshow(prob_map, cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(label="Drivable probability")
    plt.title("Drivable Area Probability Map")
    plt.axis("off")
    prob_path = os.path.join(args.output_dir, f"{base_name}_prob.png")
    plt.savefig(prob_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Probability map → {prob_path}")

    # Overlay mask
    overlay = overlay_mask_on_image(orig_np, bin_mask, alpha=0.45, color=(0, 220, 100))
    overlay_pil = Image.fromarray(overlay)
    overlay_path = os.path.join(args.output_dir, f"{base_name}_overlay.png")
    overlay_pil.save(overlay_path)
    print(f"  Overlay image  → {overlay_path}")

    # Side-by-side figure
    gt_dummy = _heuristic_mask(IMG_H, IMG_W)   # No GT for standalone images
    fig_path  = os.path.join(args.output_dir, f"{base_name}_comparison.png")
    save_prediction_figure(
        orig_np, gt_dummy, bin_mask, fig_path,
        title=f"Drivable Space Segmentation  |  FPS={fps:.1f}"
    )


def run_dataset_mode(args):
    """Run inference + evaluation on dataset images."""
    from dataset import NuScenesDrivableDataset, MEAN, STD
    from utils import compute_miou, compute_pixel_accuracy

    print(f"\nRunning in dataset mode on: {args.dataroot}")

    model = load_model(args.checkpoint)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load val records
    records = collect_samples(args.dataroot, args.version)

    # Quick manual split (same seed as dataset.py)
    import random
    random.seed(42)
    random.shuffle(records)
    n_val = max(1, int(len(records) * 0.2))
    val_records = records[:n_val]

    print(f"  Evaluating {len(val_records)} val images …\n")

    all_miou = []
    all_acc  = []
    timing   = []

    for i, rec in enumerate(val_records):
        tensor, orig_np = preprocess_image(rec["image_path"])

        # Timed prediction
        t0 = time.perf_counter()
        prob_map, bin_mask = predict(model, tensor, threshold=args.threshold)
        elapsed = time.perf_counter() - t0
        timing.append(elapsed)

        # Compute metrics against heuristic GT
        gt = _heuristic_mask(IMG_H, IMG_W)
        gt_tensor = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0)     # (1,1,H,W)
        pred_logit = torch.logit(
            torch.from_numpy(prob_map).unsqueeze(0).unsqueeze(0).clamp(1e-4, 1-1e-4)
        )
        miou = compute_miou(pred_logit, gt_tensor)
        acc  = compute_pixel_accuracy(pred_logit, gt_tensor)
        all_miou.append(miou)
        all_acc.append(acc)

        # Save first N visualizations
        if i < args.max_vis:
            base = pathlib.Path(rec["image_path"]).stem
            fig_path = os.path.join(args.output_dir, f"{i:03d}_{base}.png")
            save_prediction_figure(
                orig_np, gt, bin_mask, fig_path,
                title=f"mIoU={miou:.3f}  acc={acc:.3f}"
            )

    mean_miou = float(np.mean(all_miou))
    mean_acc  = float(np.mean(all_acc))
    mean_fps  = 1.0 / float(np.mean(timing))

    print()
    print("=" * 50)
    print(f"  EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Samples evaluated : {len(val_records)}")
    print(f"  Mean mIoU         : {mean_miou:.4f}")
    print(f"  Mean Pixel Acc    : {mean_acc:.4f}")
    print(f"  Mean FPS (CPU)    : {mean_fps:.1f}")
    print("=" * 50)

    # Also run formal FPS benchmark
    sample_tensor, _ = preprocess_image(val_records[0]["image_path"])
    measure_fps(model, sample_tensor, n_warmup=5, n_runs=args.fps_runs)


def main():
    args = get_args()

    if args.dataset_mode:
        run_dataset_mode(args)
    elif args.image:
        run_single_image(args)
    else:
        print("Please specify --image <path> or --dataset_mode")
        print("Example:")
        print("  python infer.py --image path/to/cam_front.jpg")
        print("  python infer.py --dataset_mode --dataroot ../")


if __name__ == "__main__":
    main()
