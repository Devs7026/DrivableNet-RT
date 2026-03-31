"""
train.py – GPU-optimized training loop for drivable space segmentation.

v2.0 Improvements over v1 (CPU-only):
  • Automatic GPU detection  (cuda if available, else cpu)
  • Larger default batch size (16) and epoch count (40)
  • ReduceLROnPlateau scheduler (adapts to val mIoU plateau)
  • Gradient clipping (max_norm=1.0) – prevents loss spikes
  • save_sample_predictions() every SAVE_EVERY epochs
  • DeeperUNet model (base_ch=32, ~3.5M params)
  • GPU memory stats printed each epoch (CUDA only)
  • Training curves auto-saved at end

How to run:
    # Local (CPU)
    python train.py --dataroot ../ --epochs 25 --batch_size 4 --workers 0

    # Kaggle GPU (recommended)
    python train.py --dataroot /kaggle/input/nuscenes-mini/ --epochs 40 --batch_size 16 --workers 2
"""

import os
import sys
import time
import argparse
import pathlib

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from dataset import get_dataloaders
from models.unet import DeeperUNet, count_parameters
from utils import (
    CombinedLoss,
    compute_miou,
    compute_pixel_accuracy,
    save_checkpoint,
    save_sample_predictions,
)


# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────

SAVE_EVERY = 5   # save sample prediction visualisations every N epochs


def get_args():
    p = argparse.ArgumentParser(
        description="Train DeeperUNet on nuScenes drivable space (GPU-optimized)"
    )
    p.add_argument("--dataroot",   type=str,   default="../",
                   help="Path to nuScenes dataset root (parent of v1.0-mini/)")
    p.add_argument("--version",    type=str,   default="v1.0-mini")
    p.add_argument("--epochs",     type=int,   default=40,
                   help="Total training epochs (30–50 recommended on GPU)")
    p.add_argument("--batch_size", type=int,   default=16,
                   help="Batch size (16 on GPU; 4 on CPU)")
    p.add_argument("--lr",         type=float, default=1e-3,
                   help="Initial Adam learning rate")
    p.add_argument("--checkpoint", type=str,   default="checkpoints/best_model.pth",
                   help="Path to save best model")
    p.add_argument("--resume",     type=str,   default="",
                   help="Checkpoint to resume training from")
    p.add_argument("--use_devkit", action="store_true",
                   help="Use nuScenes map API for precise masks (needs devkit)")
    p.add_argument("--workers",    type=int,   default=2,
                   help="DataLoader num_workers (0 on Windows, 2–4 on Kaggle)")
    p.add_argument("--base_ch",    type=int,   default=32,
                   help="U-Net base channel width (32 → ~3.5M params)")
    p.add_argument("--dropout",    type=float, default=0.15,
                   help="Dropout prob in bottleneck (0 to disable)")
    p.add_argument("--clip_grad",  type=float, default=1.0,
                   help="Gradient clipping max-norm (0 to disable)")
    p.add_argument("--sample_dir", type=str,   default="outputs/epoch_samples/",
                   help="Where to save epoch sample predictions")
    return p.parse_args()


# ─────────────────────────────────────────────
#  TRAINING EPOCH
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, epoch, clip_grad):
    model.train()
    total_loss = 0.0
    total_miou = 0.0
    n_batches  = len(loader)

    for i, (images, masks) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)   # non_blocking speeds GPU transfer
        masks  = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)           # slight speedup vs zero_grad()
        logits = model(images)
        loss   = criterion(logits, masks)
        loss.backward()

        # Gradient clipping prevents loss spikes when batch_size is large
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)

        optimizer.step()

        total_loss += loss.item()
        total_miou += compute_miou(logits.detach(), masks)

        # Progress: print every ~20% of epoch
        if i % max(1, n_batches // 5) == 0 or i == n_batches:
            print(
                f"    batch [{i:3d}/{n_batches}]  loss={loss.item():.4f}",
                end="\r",
                flush=True,
            )

    return total_loss / n_batches, total_miou / n_batches


# ─────────────────────────────────────────────
#  VALIDATION EPOCH
# ─────────────────────────────────────────────

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_miou = 0.0
    total_acc  = 0.0
    n_batches  = len(loader)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, masks)

        total_loss += loss.item()
        total_miou += compute_miou(logits, masks)
        total_acc  += compute_pixel_accuracy(logits, masks)

    return (
        total_loss / n_batches,
        total_miou / n_batches,
        total_acc  / n_batches,
    )


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    args = get_args()

    # ── Device ─────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 65)
    print("  DrivableNet-RT v2.0 — GPU Training")
    print("=" * 65)
    print(f"  Device       : {device}")
    if device.type == "cuda":
        print(f"  GPU          : {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version : {torch.version.cuda}")
    print(f"  Dataroot     : {args.dataroot}")
    print(f"  Epochs       : {args.epochs}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  LR           : {args.lr}")
    print(f"  Base channels: {args.base_ch}")
    print(f"  Gradient clip: {args.clip_grad}")
    print()

    # ── DataLoaders ─────────────────────────────────────────────
    print("Loading dataset …")
    nusc_obj = None
    if args.use_devkit:
        try:
            from nuscenes.nuscenes import NuScenes
            nusc_obj = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
            print("  nuScenes devkit loaded ✓")
        except ImportError:
            print("  [warning] nuscenes-devkit not installed — using heuristic masks")

    train_loader, val_loader = get_dataloaders(
        dataroot=args.dataroot,
        version=args.version,
        batch_size=args.batch_size,
        num_workers=args.workers,
        use_nuscenes_devkit=args.use_devkit,
        nusc=nusc_obj,
    )

    # ── Model ────────────────────────────────────────────────────
    model = DeeperUNet(
        in_channels=3,
        base_ch=args.base_ch,
        dropout_p=args.dropout,
    ).to(device)

    total_params = count_parameters(model)
    print(f"\nModel: DeeperUNet(base_ch={args.base_ch})  |  Parameters: {total_params:,}")

    # ── Loss Function ─────────────────────────────────────────────
    # pos_weight=2.0 compensates for class imbalance:
    # drivable pixels are typically 30–50% of the image.
    pos_weight = torch.tensor([2.0]).to(device)
    criterion  = CombinedLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=pos_weight)

    # ── Optimizer & Scheduler ─────────────────────────────────────
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # ReduceLROnPlateau reduces LR when val_mIoU stops improving.
    # More adaptive than a fixed cosine schedule for small, noisy datasets.
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",      # maximise val_mIoU
        factor=0.5,      # halve LR on plateau
        patience=5,      # wait 5 epochs before reducing
        min_lr=1e-6,
    )

    # ── Optional Resume ──────────────────────────────────────────
    start_epoch = 0
    best_miou   = 0.0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt.get("epoch", 0)
        best_miou   = ckpt.get("best_miou", 0.0)
        print(f"\nResumed from epoch {start_epoch}  best_mIoU={best_miou:.4f}")

    # ── Training Loop ─────────────────────────────────────────────
    print("\n" + "─" * 65)
    history = {"train_loss": [], "val_loss": [], "train_miou": [], "val_miou": []}

    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.time()

        # Train
        train_loss, train_miou = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, args.clip_grad
        )

        # Validate
        val_loss, val_miou, val_acc = validate(model, val_loader, criterion, device)

        # Step scheduler on val_mIoU (ReduceLROnPlateau needs the metric)
        scheduler.step(val_miou)
        current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.time() - t0

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_miou"].append(train_miou)
        history["val_miou"].append(val_miou)

        # ── Epoch summary ────────────────────────────────────────
        gpu_mem = ""
        if device.type == "cuda":
            mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
            torch.cuda.reset_peak_memory_stats(device)
            gpu_mem = f"  GPU_mem={mem_mb:.0f}MB"

        print(
            f"\nEpoch [{epoch:3d}/{args.epochs}]  {elapsed:.1f}s  lr={current_lr:.2e}{gpu_mem}\n"
            f"  train  loss={train_loss:.4f}  mIoU={train_miou:.4f}\n"
            f"  val    loss={val_loss:.4f}  mIoU={val_miou:.4f}  acc={val_acc:.4f}"
        )

        # ── Save best checkpoint ─────────────────────────────────
        if val_miou > best_miou:
            best_miou = val_miou
            save_checkpoint(
                {
                    "epoch":           epoch,
                    "model_state":     model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_miou":       best_miou,
                    "args":            vars(args),
                },
                path=args.checkpoint,
            )
            print(f"  ★ New best val mIoU = {best_miou:.4f}")

        # ── Save sample predictions ──────────────────────────────
        if epoch % SAVE_EVERY == 0 or epoch == args.epochs:
            save_sample_predictions(
                model, val_loader, device,
                save_dir=args.sample_dir,
                epoch=epoch,
            )

    # ── Done ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  Training complete!  Best val mIoU = {best_miou:.4f}")
    print(f"  Checkpoint → {args.checkpoint}")
    print("=" * 65)

    # Save curves next to the checkpoint (always writable, works on Kaggle too)
    curves_path = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "training_curves.png")
    _plot_history(history, save_path=curves_path)


# ─────────────────────────────────────────────
#  PLOT TRAINING CURVES
# ─────────────────────────────────────────────

def _plot_history(history: dict, save_path: str):
    """Save loss and mIoU training curves to disk."""
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        epochs = range(1, len(history["train_loss"]) + 1)

        # Loss curve
        axes[0].plot(epochs, history["train_loss"], label="Train Loss",  color="#e74c3c", lw=2)
        axes[0].plot(epochs, history["val_loss"],   label="Val Loss",    color="#3498db", lw=2)
        axes[0].set_title("Loss Curve",  fontweight="bold")
        axes[0].set_xlabel("Epoch");  axes[0].set_ylabel("Loss")
        axes[0].legend();             axes[0].grid(True, alpha=0.3)

        # mIoU curve
        axes[1].plot(epochs, history["train_miou"], label="Train mIoU", color="#2ecc71", lw=2)
        axes[1].plot(epochs, history["val_miou"],   label="Val mIoU",   color="#f39c12", lw=2)
        axes[1].set_title("mIoU Curve", fontweight="bold")
        axes[1].set_xlabel("Epoch");  axes[1].set_ylabel("mIoU")
        axes[1].legend();             axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"\n  Training curves saved → {save_path}")
    except Exception as e:
        print(f"\n  [warning] Could not plot curves: {e}")


if __name__ == "__main__":
    main()
