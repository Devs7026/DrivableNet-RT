"""
train.py – CPU-optimized training loop for drivable space segmentation.

How to run:
    python train.py

Key settings (edit at the top of main()):
    DATAROOT      – path to nuScenes dataset root
    EPOCHS        – number of training epochs (20–30)
    BATCH_SIZE    – images per batch (2–4 for CPU)
    LR            – Adam learning rate
    CHECKPOINT    – where to save the best model
"""

import os
import sys
import time
import argparse
import pathlib

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── Local imports ──────────────────────────────────────────────
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from dataset import get_dataloaders
from models.unet import SmallUNet, count_parameters
from utils import CombinedLoss, compute_miou, compute_pixel_accuracy, save_checkpoint


# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser(description="Train SmallUNet on nuScenes drivable space")
    p.add_argument("--dataroot",   type=str,   default="../",
                   help="Path to nuScenes dataset root (parent of v1.0-mini/)")
    p.add_argument("--version",    type=str,   default="v1.0-mini")
    p.add_argument("--epochs",     type=int,   default=25)
    p.add_argument("--batch_size", type=int,   default=4)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--checkpoint", type=str,   default="checkpoints/best_model.pth")
    p.add_argument("--resume",     type=str,   default="",
                   help="Path to checkpoint to resume from")
    p.add_argument("--use_devkit", action="store_true",
                   help="Use nuScenes map API for precise masks (requires devkit)")
    p.add_argument("--workers",    type=int,   default=0,
                   help="DataLoader num_workers (keep 0 on Windows)")
    return p.parse_args()


# ─────────────────────────────────────────────
#  TRAINING EPOCH
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    total_miou = 0.0
    n_batches   = len(loader)

    for i, (images, masks) in enumerate(loader, 1):
        images = images.to(device)        # (B, 3, H, W)
        masks  = masks.to(device)         # (B, 1, H, W)

        optimizer.zero_grad()
        logits = model(images)            # (B, 1, H, W)
        loss   = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_miou += compute_miou(logits.detach(), masks)

        # Progress indicator (print every 10 batches)
        if i % max(1, n_batches // 5) == 0 or i == n_batches:
            print(
                f"    batch [{i:3d}/{n_batches}]  "
                f"loss={loss.item():.4f}",
                end="\r",
                flush=True,
            )

    avg_loss = total_loss / n_batches
    avg_miou = total_miou / n_batches
    return avg_loss, avg_miou


# ─────────────────────────────────────────────
#  VALIDATION EPOCH
# ─────────────────────────────────────────────

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss  = 0.0
    total_miou  = 0.0
    total_acc   = 0.0
    n_batches   = len(loader)

    for images, masks in loader:
        images = images.to(device)
        masks  = masks.to(device)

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
    device = torch.device("cpu")      # CPU-only training

    print("=" * 60)
    print("  Drivable Space Segmentation – Training")
    print("=" * 60)
    print(f"  Device     : {device}")
    print(f"  Dataroot   : {args.dataroot}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  LR         : {args.lr}")
    print()

    # ── DataLoaders ─────────────────────────────────────────
    print("Loading dataset …")
    nusc_obj = None
    if args.use_devkit:
        try:
            from nuscenes.nuscenes import NuScenes
            nusc_obj = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
            print("  nuScenes devkit loaded ✓")
        except ImportError:
            print("  [warning] nuscenes-devkit not installed – using heuristic masks")

    train_loader, val_loader = get_dataloaders(
        dataroot=args.dataroot,
        version=args.version,
        batch_size=args.batch_size,
        num_workers=args.workers,
        use_nuscenes_devkit=args.use_devkit,
        nusc=nusc_obj,
    )

    # ── Model ───────────────────────────────────────────────
    model = SmallUNet(in_channels=3, base_ch=16).to(device)
    total_params = count_parameters(model)
    print(f"\nModel: SmallUNet  |  Parameters: {total_params:,}")

    # ── Loss Function ────────────────────────────────────────
    # Give higher weight to the drivable class to handle class imbalance.
    # Positive class (drivable) often covers only ~30–40% of pixels.
    pos_weight = torch.tensor([2.0])   # weight for drivable class
    criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=pos_weight)

    # ── Optimizer & Scheduler ────────────────────────────────
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    # ── Optional Resume ──────────────────────────────────────
    start_epoch = 0
    best_miou   = 0.0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt.get("epoch", 0)
        best_miou   = ckpt.get("best_miou", 0.0)
        print(f"\nResumed from epoch {start_epoch}  best_mIoU={best_miou:.4f}")

    # ── Training Loop ────────────────────────────────────────
    print("\n" + "─" * 60)
    history = {"train_loss": [], "val_loss": [], "train_miou": [], "val_miou": []}

    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.time()

        # Train
        train_loss, train_miou = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )

        # Validate
        val_loss, val_miou, val_acc = validate(
            model, val_loader, criterion, device
        )

        scheduler.step()

        elapsed = time.time() - t0

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_miou"].append(train_miou)
        history["val_miou"].append(val_miou)

        # Print epoch summary
        print(
            f"\nEpoch [{epoch:3d}/{args.epochs}]  "
            f"time={elapsed:.1f}s  |  "
            f"train_loss={train_loss:.4f}  train_mIoU={train_miou:.4f}  |  "
            f"val_loss={val_loss:.4f}  val_mIoU={val_miou:.4f}  "
            f"val_acc={val_acc:.4f}"
        )

        # ── Save best checkpoint ─────────────────────────────
        if val_miou > best_miou:
            best_miou = val_miou
            save_checkpoint(
                {
                    "epoch":          epoch,
                    "model_state":    model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_miou":      best_miou,
                    "args":           vars(args),
                },
                path=args.checkpoint,
            )
            print(f"  ★ New best mIoU = {best_miou:.4f}")

    # ── Done ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  Training complete!  Best val mIoU = {best_miou:.4f}")
    print(f"  Checkpoint → {args.checkpoint}")
    print("=" * 60)

    # Plot training curves (optional)
    _plot_history(history, save_path="checkpoints/training_curves.png")


def _plot_history(history: dict, save_path: str):
    """Save loss and mIoU curves."""
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        epochs = range(1, len(history["train_loss"]) + 1)

        axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#e74c3c")
        axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   color="#3498db")
        axes[0].set_title("Loss Curve")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, history["train_miou"], label="Train mIoU", color="#2ecc71")
        axes[1].plot(epochs, history["val_miou"],   label="Val mIoU",   color="#f39c12")
        axes[1].set_title("mIoU Curve")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("mIoU")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"\n  Training curves saved → {save_path}")
    except Exception as e:
        print(f"\n  [warning] Could not plot curves: {e}")


if __name__ == "__main__":
    main()
