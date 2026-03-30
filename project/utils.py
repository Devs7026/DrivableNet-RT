"""
utils.py – Loss functions, metrics, and visualization helpers.

Implements:
  - DiceLoss
  - CombinedLoss (BCE + Dice)
  - mean Intersection-over-Union (mIoU)
  - save_prediction_figure
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
#  LOSS FUNCTIONS
# ─────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.
    Works on logits – applies sigmoid internally.
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)                    # (B, 1, H, W)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1).float()
        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs_flat.sum() + targets_flat.sum() + self.smooth
        )
        return 1.0 - dice


class CombinedLoss(nn.Module):
    """
    Combined Binary Cross-Entropy + Dice Loss.
    Effective for class imbalance (drivable vs non-drivable).

    Args:
        bce_weight  – weight on BCE term  (default 0.5)
        dice_weight – weight on Dice term (default 0.5)
        pos_weight  – BCEWithLogitsLoss positive class weight tensor
    """
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: torch.Tensor | None = None,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets.float())
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


# ─────────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────────

def compute_miou(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> float:
    """
    Compute mean Intersection-over-Union for binary segmentation.

    Args:
        preds   – raw logits (B, 1, H, W) or probabilities
        targets – binary ground truth (B, 1, H, W)

    Returns:
        Mean IoU across both classes as a Python float.
    """
    probs = torch.sigmoid(preds)
    pred_mask = (probs > threshold).long()
    target_mask = targets.long()

    iou_list = []
    for cls in [0, 1]:
        pred_cls = (pred_mask == cls)
        tgt_cls = (target_mask == cls)
        intersection = (pred_cls & tgt_cls).sum().float()
        union = (pred_cls | tgt_cls).sum().float()
        if union == 0:
            # Class absent in both pred and target → perfect for this class
            iou_list.append(1.0)
        else:
            iou_list.append((intersection / (union + eps)).item())

    return float(np.mean(iou_list))


def compute_pixel_accuracy(
    preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5
) -> float:
    """Simple pixel-wise accuracy."""
    probs = torch.sigmoid(preds)
    pred_mask = (probs > threshold).long()
    correct = (pred_mask == targets.long()).sum().item()
    total = targets.numel()
    return correct / total


# ─────────────────────────────────────────────
#  VISUALIZATION
# ─────────────────────────────────────────────

def save_prediction_figure(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    save_path: str,
    title: str = "",
) -> None:
    """
    Save a side-by-side figure: original | ground truth | prediction.

    Args:
        image     – RGB numpy array (H, W, 3), uint8
        gt_mask   – binary numpy array (H, W), values 0/1
        pred_mask – binary numpy array (H, W), values 0/1
        save_path – file path to save the PNG
        title     – optional suptitle
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(gt_mask, cmap="RdYlGn", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(pred_mask, cmap="RdYlGn", vmin=0, vmax=1)
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {save_path}")


def overlay_mask_on_image(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """
    Overlay a binary mask on an RGB image with a given color and transparency.

    Returns:
        RGB numpy array (H, W, 3), uint8
    """
    overlay = image.copy()
    mask_bool = mask.astype(bool)
    overlay[mask_bool] = (
        (1 - alpha) * overlay[mask_bool] + alpha * np.array(color)
    ).astype(np.uint8)
    return overlay


# ─────────────────────────────────────────────
#  CHECKPOINT HELPERS
# ─────────────────────────────────────────────

def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)
    print(f"  [checkpoint] saved → {path}")


def load_checkpoint(path: str, model: nn.Module, optimizer=None):
    """
    Load checkpoint into model (and optionally optimizer).

    Returns:
        epoch (int), best_miou (float)
    """
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    epoch = ckpt.get("epoch", 0)
    best_miou = ckpt.get("best_miou", 0.0)
    print(f"  [checkpoint] loaded epoch {epoch}, best_mIoU={best_miou:.4f} ← {path}")
    return epoch, best_miou
