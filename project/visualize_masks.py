"""
visualize_masks.py – Quick utility to preview dataset images + generated masks
before training. Useful to verify the pipeline is working correctly.

Usage:
    python visualize_masks.py --dataroot ../ --n 6
"""

import sys
import os
import argparse
import pathlib
import random

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from dataset import collect_samples, _heuristic_mask, IMG_H, IMG_W, augment_pair, MEAN, STD
import torchvision.transforms as T



def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot", type=str, default="../")
    p.add_argument("--version",  type=str, default="v1.0-mini")
    p.add_argument("--n",        type=int, default=6, help="Number of samples to show")
    p.add_argument("--output",   type=str, default="outputs/dataset_preview.png")
    return p.parse_args()


def main():
    args = get_args()
    records = collect_samples(args.dataroot, args.version)
    if len(records) == 0:
        print("❌ No samples found. Check dataset path or filtering.")
        return
    random.seed(0)
    selected = random.sample(records, min(args.n, len(records)))

    fig, axes = plt.subplots(len(selected), 3, figsize=(14, 4 * len(selected)))
    if len(selected) == 1:
        axes = [axes]

    to_tensor = T.ToTensor()
    normalize = T.Normalize(mean=MEAN, std=STD)

    for row, rec in enumerate(selected):
        img = Image.open(rec["image_path"]).convert("RGB")
        W, H = img.size
        mask_np = _heuristic_mask(H, W)

        # Augmented + resized
        img_aug, mask_aug = augment_pair(img, Image.fromarray(mask_np * 255), split="train")
        img_np = np.array(img_aug)
        mask_final = (np.array(mask_aug) > 127).astype(np.uint8)

        # Overlay
        overlay = img_np.copy()
        overlay[mask_final.astype(bool)] = (
            0.5 * overlay[mask_final.astype(bool)] + 0.5 * np.array([0, 200, 80])
        ).astype(np.uint8)

        axes[row][0].imshow(img_aug)
        axes[row][0].set_title("Input (resized)" if row == 0 else "")
        axes[row][0].axis("off")

        axes[row][1].imshow(mask_final, cmap="RdYlGn", vmin=0, vmax=1)
        axes[row][1].set_title("Binary Mask" if row == 0 else "")
        axes[row][1].axis("off")

        axes[row][2].imshow(overlay)
        axes[row][2].set_title("Overlay" if row == 0 else "")
        axes[row][2].axis("off")

    plt.suptitle("Dataset Preview – Drivable Space Masks", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    plt.savefig(args.output, dpi=100, bbox_inches="tight")
    print(f"Preview saved → {args.output}")
    plt.show()


if __name__ == "__main__":
    main()
