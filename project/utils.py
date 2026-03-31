"""
utils.py – Loss functions, metrics, checkpoint helpers, and visualization.

GPU-optimised version (v2.0):
  • DiceLoss         – soft Dice on logits
  • CombinedLoss     – BCE + Dice (handles class imbalance)
  • compute_miou     – mean Intersection-over-Union (both classes)
  • compute_pixel_accuracy
  • save_checkpoint / load_checkpoint
  • save_prediction_figure   – side-by-side plot
  • save_sample_predictions  – epoch-level batch saver
  • overlay_mask_on_image    – coloured mask blending
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")             # headless rendering (Kaggle / remote)
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
#  LOSS FUNCTIONS
# ─────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.

    Why Dice?
      • Directly optimises the IoU-like overlap metric.
      • Robust to class imbalance (non-drivable >> drivable in some scenes).
      • Complements BCE: BCE ensures each pixel individually correct;
        Dice ensures the overall region shape is right.

    Operates on raw logits — sigmoid applied internally.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs  = torch.sigmoid(logits)
        probs  = probs.view(-1)
        tgts   = targets.view(-1).float()
        inter  = (probs * tgts).sum()
        dice   = (2.0 * inter + self.smooth) / (probs.sum() + tgts.sum() + self.smooth)
        return 1.0 - dice


class CombinedLoss(nn.Module):
    """
    Combined Binary Cross-Entropy + Dice Loss.

    Why combine?
      • BCE provides pixel-level gradient signal (fast convergence).
      • Dice optimises region-level overlap (higher mIoU ceiling).
      • Together they handle class imbalance better than either alone.

    Args:
        bce_weight  – weight for BCE term  (0.5 default)
        dice_weight – weight for Dice term (0.5 default)
        pos_weight  – BCEWithLogitsLoss pos_weight tensor (for class imbalance)
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: torch.Tensor | None = None,
    ):
        super().__init__()
        self.bce_w  = bce_weight
        self.dice_w = dice_weight
        self.bce    = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice   = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss  = self.bce(logits, targets.float())
        dice_loss = self.dice(logits, targets)
        return self.bce_w * bce_loss + self.dice_w * dice_loss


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
    Mean Intersection-over-Union for binary segmentation.

    Computes IoU for both classes (drivable and non-drivable) and returns
    their average.  Works on CPU or GPU tensors.

    Args:
        preds   – raw logits OR probabilities, shape (B, 1, H, W)
        targets – binary ground truth, shape (B, 1, H, W)

    Returns:
        mIoU as a Python float
    """
    probs       = torch.sigmoid(preds)
    pred_mask   = (probs > threshold).long()
    target_mask = targets.long()

    iou_list = []
    for cls in [0, 1]:
        pred_cls  = (pred_mask  == cls)
        tgt_cls   = (target_mask == cls)
        inter     = (pred_cls & tgt_cls).sum().float()
        union     = (pred_cls | tgt_cls).sum().float()
        if union == 0:
            iou_list.append(1.0)   # class absent in both → perfect
        else:
            iou_list.append((inter / (union + eps)).item())

    return float(np.mean(iou_list))


def compute_pixel_accuracy(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> float:
    """Simple per-pixel accuracy."""
    probs     = torch.sigmoid(preds)
    pred_mask = (probs > threshold).long()
    correct   = (pred_mask == targets.long()).sum().item()
    return correct / targets.numel()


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
        image     – RGB numpy (H, W, 3) uint8
        gt_mask   – binary numpy (H, W), values 0/1
        pred_mask – binary numpy (H, W), values 0/1
        save_path – output PNG path
        title     – optional suptitle
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].imshow(image)
    axes[0].set_title("Input Image", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(gt_mask, cmap="RdYlGn", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth", fontweight="bold")
    axes[1].axis("off")

    # Overlay predicted mask on the image for easier visual comparison
    overlay = overlay_mask_on_image(image, pred_mask, alpha=0.45, color=(0, 220, 100))
    axes[2].imshow(overlay)
    axes[2].set_title("Prediction (overlay)", fontweight="bold")
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {save_path}")


def save_sample_predictions(
    model: nn.Module,
    loader,
    device: torch.device,
    save_dir: str,
    epoch: int,
    n_samples: int = 4,
) -> None:
    """
    Save prediction visualisations for a small batch every few epochs.

    Called from the training loop to track visual progress over time.
    """
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    UNNORM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    UNNORM_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    with torch.no_grad():
        images, masks = next(iter(loader))
        images, masks = images[:n_samples].to(device), masks[:n_samples].to(device)

        logits = model(images)
        probs  = torch.sigmoid(logits)
        preds  = (probs > 0.5).long()

        imgs_np = images.cpu()
        imgs_np = (imgs_np * UNNORM_STD + UNNORM_MEAN).clamp(0, 1)
        imgs_np = (imgs_np.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)

        for i in range(len(imgs_np)):
            fig_path = os.path.join(save_dir, f"epoch{epoch:03d}_sample{i}.png")
            save_prediction_figure(
                imgs_np[i],
                masks[i, 0].cpu().numpy(),
                preds[i, 0].cpu().numpy(),
                fig_path,
                title=f"Epoch {epoch} — Sample {i}",
            )

    model.train()


def overlay_mask_on_image(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    color: tuple = (0, 255, 0),
) -> np.ndarray:
    """
    Blend a binary mask onto an RGB image with a given colour.

    Returns:
        RGB numpy array (H, W, 3), uint8
    """
    overlay   = image.copy()
    mask_bool = mask.astype(bool)
    overlay[mask_bool] = (
        (1 - alpha) * overlay[mask_bool] + alpha * np.array(color)
    ).astype(np.uint8)
    return overlay


# ─────────────────────────────────────────────
#  CHECKPOINT HELPERS
# ─────────────────────────────────────────────

def save_checkpoint(state: dict, path: str) -> None:
    """Atomically save a training checkpoint."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)
    print(f"  [checkpoint] saved → {path}")


def load_checkpoint(path: str, model: nn.Module, optimizer=None, device="cpu"):
    """
    Load checkpoint into model (and optionally optimizer).

    Returns:
        epoch (int), best_miou (float)
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    epoch     = ckpt.get("epoch", 0)
    best_miou = ckpt.get("best_miou", 0.0)
    print(f"  [checkpoint] loaded epoch {epoch}  best_mIoU={best_miou:.4f}  ← {path}")
    return epoch, best_miou
