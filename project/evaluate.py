"""
evaluate.py – Full evaluation with confusion matrix and per-class IoU.

v2.0: GPU-compatible; loads DeeperUNet; device auto-detected.

Usage:
    python evaluate.py --checkpoint checkpoints/best_model.pth --dataroot ../
"""

import os
import sys
import pathlib
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from dataset import NuScenesDrivableDataset
from models.unet import DeeperUNet, count_parameters
from utils import (
    compute_miou,
    compute_pixel_accuracy,
    save_prediction_figure,
    load_checkpoint,
)
from dataset import IMG_H, IMG_W


def get_args():
    p = argparse.ArgumentParser(description="DrivableNet-RT v2.0 – Evaluation")
    p.add_argument("--checkpoint",  type=str,   default="checkpoints/best_model.pth")
    p.add_argument("--dataroot",    type=str,   default="../")
    p.add_argument("--version",     type=str,   default="v1.0-mini")
    p.add_argument("--batch_size",  type=int,   default=8)
    p.add_argument("--output_dir",  type=str,   default="outputs/eval/")
    p.add_argument("--max_vis",     type=int,   default=15)
    p.add_argument("--base_ch",     type=int,   default=32,
                   help="Must match training base_ch")
    p.add_argument("--workers",     type=int,   default=0)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, val_loader, device, output_dir, max_vis=10):
    """
    Compute per-class IoU, pixel accuracy, and confusion matrix.
    Saves --max_vis prediction visualisations.
    """
    model.eval()
    os.makedirs(output_dir, exist_ok=True)

    # Accumulate confusion matrix: conf[true][pred]
    conf  = np.zeros((2, 2), dtype=np.int64)
    n_vis = 0

    UNNORM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    UNNORM_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    for batch_idx, (images, masks) in enumerate(val_loader):
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        logits = model(images)
        probs  = torch.sigmoid(logits)
        preds  = (probs > 0.5).long()

        P = preds.squeeze(1).cpu().numpy()    # (B, H, W)
        G = masks.squeeze(1).cpu().numpy()    # (B, H, W)

        # Accumulate confusion matrix
        for p_img, g_img in zip(P, G):
            for t in [0, 1]:
                for pred in [0, 1]:
                    conf[t][pred] += int(((g_img == t) & (p_img == pred)).sum())

        # Save visualisations
        if n_vis < max_vis:
            imgs_np = images.cpu()
            imgs_np = (imgs_np * UNNORM_STD + UNNORM_MEAN).clamp(0, 1)
            imgs_np = (imgs_np.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)

            for b in range(images.shape[0]):
                if n_vis >= max_vis:
                    break
                fig_path = os.path.join(output_dir, f"val_{batch_idx:03d}_{b}.png")
                save_prediction_figure(
                    imgs_np[b], G[b], P[b], fig_path,
                    title=f"Val sample {batch_idx * val_loader.batch_size + b}",
                )
                n_vis += 1

    # ── Per-class IoU ────────────────────────────────────────────
    iou_per_class = []
    for cls in [0, 1]:
        tp    = conf[cls][cls]
        fp    = conf[:, cls].sum() - tp
        fn    = conf[cls, :].sum() - tp
        denom = tp + fp + fn
        iou_per_class.append(tp / denom if denom > 0 else 1.0)

    mean_iou     = float(np.mean(iou_per_class))
    total_correct = conf.diagonal().sum()
    total_pixels  = conf.sum()
    pixel_acc     = total_correct / total_pixels if total_pixels > 0 else 0.0

    # ── Print report ─────────────────────────────────────────────
    print()
    print("╔══════════════════════════════════════════╗")
    print("║        EVALUATION RESULTS  v2.0          ║")
    print("╠══════════════════════════════════════════╣")
    print(f"║  IoU  – Non-Drivable (cls 0) : {iou_per_class[0]:.4f}   ║")
    print(f"║  IoU  – Drivable     (cls 1) : {iou_per_class[1]:.4f}   ║")
    print(f"║  mIoU                        : {mean_iou:.4f}   ║")
    print(f"║  Pixel Accuracy              : {pixel_acc:.4f}   ║")
    print("╚══════════════════════════════════════════╝")

    # ── Confusion matrix plot ─────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(conf, interpolation="nearest", cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_title("Confusion Matrix\n(rows=True, cols=Predicted)", fontsize=13)
        ax.set_xticks([0, 1]);  ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-Driv.", "Drivable"])
        ax.set_yticklabels(["Non-Driv.", "Drivable"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{conf[i, j]:,}", ha="center", va="center",
                        fontsize=12,
                        color="white" if conf[i, j] > conf.max() / 2 else "black")
        plt.tight_layout()
        cm_path = os.path.join(output_dir, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=100)
        plt.close()
        print(f"  Confusion matrix → {cm_path}")
    except Exception as e:
        print(f"  [warning] Could not plot confusion matrix: {e}")

    return mean_iou, pixel_acc


def main():
    args   = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 55)
    print("  DrivableNet-RT v2.0 – Evaluation")
    print(f"  Device: {device}")
    print("=" * 55)

    val_ds = NuScenesDrivableDataset(args.dataroot, args.version, split="val")
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = DeeperUNet(in_channels=3, base_ch=args.base_ch)
    if os.path.exists(args.checkpoint):
        load_checkpoint(args.checkpoint, model, device=str(device))
    else:
        print(f"  [warning] No checkpoint at {args.checkpoint} — using random weights")

    model.to(device)
    print(f"  Parameters : {count_parameters(model):,}")

    evaluate(model, val_loader, device, args.output_dir, max_vis=args.max_vis)


if __name__ == "__main__":
    main()
