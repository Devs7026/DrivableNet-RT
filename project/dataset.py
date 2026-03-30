"""
dataset.py – nuScenes Drivable Space Dataset for binary segmentation.

Strategy
--------
nuScenes-mini contains camera images but no per-pixel drivable-area
masks directly.  We generate binary masks using the nuScenes map API's
drivable_area layer projected onto each camera's image plane via:
    ego_pose → calibrated_sensor → camera intrinsics → image plane

If the nuScenes devkit is NOT installed we fall back to a simple
heuristic mask (lower 40 % of the image is drivable) so the pipeline
remains runnable for quick CPU experiments.

Sampling strategy
-----------------
CAM_FRONT only (richest drivable-area content) + every-N-th frame to
keep the dataset size manageable on a CPU machine.
"""

import os
import json
import random
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────

IMG_H, IMG_W = 128, 256          # training resolution (tiny → fast CPU training)
CAMERA_CHANNEL = "CAM_FRONT"     # use front camera only
SAMPLE_STRIDE  = 1               # use every N-th annotated sample (increase if slow)
DRIVABLE_LOWER_FRAC = 0.40       # heuristic fallback: bottom X% is "drivable"


# ─────────────────────────────────────────────
#  MASK GENERATION
# ─────────────────────────────────────────────

def _heuristic_mask(h: int, w: int, lower_frac: float = DRIVABLE_LOWER_FRAC) -> np.ndarray:
    """
    Fallback: mark the bottom `lower_frac` of the image as drivable (1)
    and the rest as non-drivable (0).

    This is a rough but fast approximation that lets training proceed
    without the full nuScenes devkit.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    cut = int(h * (1.0 - lower_frac))
    mask[cut:, :] = 1
    return mask


def _nuscenes_mask(nusc, sample_token: str, cam_channel: str) -> np.ndarray | None:
    """
    Generate a precise drivable-area mask using the nuScenes map API.

    Requires:
      pip install nuscenes-devkit

    Returns:
      (H_orig, W_orig) uint8 mask   – 1 = drivable, 0 = background
      or None if generation fails.
    """
    try:
        from nuscenes.map_expansion.map_api import NuScenesMap
        from nuscenes.utils.geometry_utils import view_points
        from pyquaternion import Quaternion
        import cv2

        sample = nusc.get("sample", sample_token)
        cam_data = nusc.get("sample_data", sample["data"][cam_channel])
        img_path = os.path.join(nusc.dataroot, cam_data["filename"])

        img = Image.open(img_path)
        W, H = img.size

        # Calibrated sensor: intrinsic K, rotation, translation
        cs = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
        K = np.array(cs["camera_intrinsic"])
        cam_rot = Quaternion(cs["rotation"])
        cam_trans = np.array(cs["translation"])

        # Ego pose at this timestamp
        ep = nusc.get("ego_pose", cam_data["ego_pose_token"])
        ego_rot = Quaternion(ep["rotation"])
        ego_trans = np.array(ep["translation"])

        # Load the top-down map
        scene = nusc.get("scene", sample["scene_token"])
        log = nusc.get("log", scene["log_token"])
        map_name = log["location"]
        nusc_map = NuScenesMap(dataroot=nusc.dataroot, map_name=map_name)

        # Get all drivable-area polygons near ego
        patch_box = (
            ego_trans[0], ego_trans[1],
            100.0, 100.0            # 100 m × 100 m patch around ego
        )
        patch_angle = 0.0
        layer_names = ["drivable_area"]
        map_records = nusc_map.get_map_mask(
            patch_box, patch_angle, layer_names, canvas_size=(200, 200)
        )
        # map_records shape: (1, 200, 200) for drivable_area

        # We take a simpler but robust path: project 3-D road polygon
        # vertices directly from BEV map → image plane.
        # For speed we use the BEV rasterization trick instead.
        drivable_bev = (map_records[0] > 0).astype(np.uint8)

        # Convert BEV pixel to world coords
        # (map_records covers patch_box centered at ego)
        map_h, map_w = drivable_bev.shape
        scale_x = 100.0 / map_w  # meters per pixel
        scale_y = 100.0 / map_h

        # Only consider pixels marked as drivable in BEV
        ys_bev, xs_bev = np.where(drivable_bev > 0)

        if len(xs_bev) == 0:
            return None

        # BEV → world coords (patch centred at ego_trans)
        world_x = (xs_bev - map_w / 2) * scale_x + ego_trans[0]
        world_y = (ys_bev - map_h / 2) * scale_y + ego_trans[1]
        world_z = np.zeros_like(world_x) + 0.0     # road level z ≈ 0

        pts_world = np.stack([world_x, world_y, world_z], axis=1)  # (N, 3)

        # World → ego frame
        pts_ego = (ego_rot.inverse.rotation_matrix @ (pts_world - ego_trans).T).T

        # Ego → camera frame
        pts_cam = (cam_rot.inverse.rotation_matrix @ (pts_ego - cam_trans).T).T

        # Filter: keep only points in front of camera (Z > 0)
        front = pts_cam[:, 2] > 0.1
        pts_cam = pts_cam[front]

        if len(pts_cam) == 0:
            return None

        # Project to image plane
        pts_img = (K @ pts_cam.T).T           # (N, 3)
        pts_img[:, 0] /= pts_img[:, 2]
        pts_img[:, 1] /= pts_img[:, 2]

        u = np.round(pts_img[:, 0]).astype(int)
        v = np.round(pts_img[:, 1]).astype(int)

        # Keep only in-image points
        valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v = u[valid], v[valid]

        mask = np.zeros((H, W), dtype=np.uint8)
        mask[v, u] = 1

        # Morphological dilation to fill gaps from sparse projection
        kernel = np.ones((15, 15), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask.astype(np.float32), (11, 11), 0)
        mask = (mask > 0.3).astype(np.uint8)

        return mask

    except Exception as e:
        warnings.warn(f"nuScenes map projection failed ({e}). Using heuristic mask.")
        return None


# ─────────────────────────────────────────────
#  COLLECT IMAGE PATHS
# ─────────────────────────────────────────────

def collect_samples(dataroot: str, version: str = "v1.0-mini") -> list[dict]:
    """
    Parse nuScenes JSON metadata to collect (image_path, sample_token) tuples
    for CAM_FRONT images.

    Args:
        dataroot – path to dataset root (where v1.0-mini/ lives)
        version  – nuScenes split folder name

    Returns:
        List of dicts with keys: "image_path", "sample_token"
    """
    meta_dir = Path(dataroot) / version

    # Load only the tables we need (fast JSON parse)
    with open(meta_dir / "sample_data.json") as f:
        sample_data = json.load(f)
    with open(meta_dir / "sample.json") as f:
        sample_table = {s["token"]: s for s in json.load(f)}

    records = []
    seen_samples = set()

    for sd in sample_data:
        # Only key-frames from the front camera
        if CAMERA_CHANNEL not in sd["filename"]:
            continue
        if not sd["is_key_frame"]:
            continue

        sample_token = sd["sample_token"]
        if sample_token in seen_samples:
            continue
        seen_samples.add(sample_token)

        img_path = Path(dataroot) / sd["filename"]
        if not img_path.exists():
            continue

        records.append(
            {
                "image_path": str(img_path),
                "sample_token": sample_token,
            }
        )

    # Apply stride to reduce dataset size on CPU
    records = records[::SAMPLE_STRIDE]
    print(f"  Loaded {len(records)} CAM_FRONT key-frames after stride={SAMPLE_STRIDE}")
    return records


# ─────────────────────────────────────────────
#  AUGMENTATION HELPERS
# ─────────────────────────────────────────────

def augment_pair(
    image: Image.Image, mask: Image.Image, split: Literal["train", "val"] = "train"
):
    """
    Apply lightweight augmentations to (image, mask) pair.
    Mask uses nearest-neighbour to preserve binary values.
    """
    if split != "train":
        # Val/test: only resize
        image = image.resize((IMG_W, IMG_H), Image.BILINEAR)
        mask  = mask.resize((IMG_W, IMG_H), Image.NEAREST)
        return image, mask

    # 1. Resize
    image = image.resize((IMG_W, IMG_H), Image.BILINEAR)
    mask  = mask.resize((IMG_W, IMG_H), Image.NEAREST)

    # 2. Random horizontal flip (50 %)
    if random.random() < 0.5:
        image = TF.hflip(image)
        mask  = TF.hflip(mask)

    # 3. Random brightness / contrast (lightweight)
    if random.random() < 0.5:
        brightness_factor = random.uniform(0.8, 1.2)
        image = TF.adjust_brightness(image, brightness_factor)

    if random.random() < 0.4:
        contrast_factor = random.uniform(0.8, 1.2)
        image = TF.adjust_contrast(image, contrast_factor)

    # 4. Small Gaussian blur occasionally (simulates motion blur / fog)
    if random.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(radius=1))

    return image, mask


# ─────────────────────────────────────────────
#  DATASET CLASS
# ─────────────────────────────────────────────

# ImageNet-style normalization (standard for CNNs trained from scratch too)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

TO_TENSOR = T.ToTensor()
NORMALIZE  = T.Normalize(mean=MEAN, std=STD)


class NuScenesDrivableDataset(Dataset):
    """
    PyTorch Dataset for binary drivable-space segmentation on nuScenes.

    Each item:
      image  – FloatTensor (3, H, W)  – normalized
      mask   – LongTensor  (1, H, W)  – 0=non-drivable, 1=drivable

    Args:
        dataroot      – path to nuScenes root dir
        version       – nuScenes version string ("v1.0-mini")
        split         – "train" or "val"
        val_fraction  – fraction of data reserved for validation
        use_nuscenes_devkit – attempt to use map API for precise masks
        nusc          – pre-loaded NuScenes object (optional, avoids reload)
    """

    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        split: Literal["train", "val"] = "train",
        val_fraction: float = 0.2,
        use_nuscenes_devkit: bool = False,
        nusc=None,
    ):
        super().__init__()
        self.dataroot = dataroot
        self.split    = split
        self.use_ndkit = use_nuscenes_devkit
        self.nusc     = nusc

        all_records = collect_samples(dataroot, version)

        # Deterministic train/val split
        random.seed(42)
        random.shuffle(all_records)
        n_val = max(1, int(len(all_records) * val_fraction))
        if split == "val":
            self.records = all_records[:n_val]
        else:
            self.records = all_records[n_val:]

        print(f"  [{split}] {len(self.records)} samples")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = rec["image_path"]
        sample_token = rec["sample_token"]

        # ── Load image ──────────────────────────────────────
        image = Image.open(img_path).convert("RGB")
        W_orig, H_orig = image.size

        # ── Generate mask ───────────────────────────────────
        if self.use_ndkit and self.nusc is not None:
            mask_np = _nuscenes_mask(self.nusc, sample_token, CAMERA_CHANNEL)
            if mask_np is None:
                mask_np = _heuristic_mask(H_orig, W_orig)
        else:
            mask_np = _heuristic_mask(H_orig, W_orig)

        mask_pil = Image.fromarray(mask_np * 255)  # [0,255] for PIL ops

        # ── Augmentation + resize ───────────────────────────
        image, mask_pil = augment_pair(image, mask_pil, split=self.split)

        # ── To tensors ──────────────────────────────────────
        img_tensor = NORMALIZE(TO_TENSOR(image))               # (3, H, W) float
        mask_np_small = np.array(mask_pil)                     # (H, W) 0 or 255
        mask_binary = (mask_np_small > 127).astype(np.int64)  # 0 or 1
        mask_tensor = torch.from_numpy(mask_binary).unsqueeze(0)  # (1, H, W)

        return img_tensor, mask_tensor


# ─────────────────────────────────────────────
#  DATALOADER FACTORY
# ─────────────────────────────────────────────

def get_dataloaders(
    dataroot: str,
    version: str = "v1.0-mini",
    batch_size: int = 4,
    num_workers: int = 0,            # keep 0 on Windows to avoid multiprocessing issues
    val_fraction: float = 0.2,
    use_nuscenes_devkit: bool = False,
    nusc=None,
) -> tuple[DataLoader, DataLoader]:
    """
    Create train and validation DataLoaders.

    Args:
        dataroot  – path to nuScenes dataset root
        batch_size – samples per batch (2–4 for CPU)
        num_workers – number of data-loading workers (0 = main process)

    Returns:
        (train_loader, val_loader)
    """
    train_ds = NuScenesDrivableDataset(
        dataroot, version, split="train",
        val_fraction=val_fraction,
        use_nuscenes_devkit=use_nuscenes_devkit, nusc=nusc,
    )
    val_ds = NuScenesDrivableDataset(
        dataroot, version, split="val",
        val_fraction=val_fraction,
        use_nuscenes_devkit=use_nuscenes_devkit, nusc=nusc,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    print(f"\n  DataLoaders ready:")
    print(f"    train batches : {len(train_loader)}  (batch_size={batch_size})")
    print(f"    val   batches : {len(val_loader)}")
    return train_loader, val_loader


# ─────────────────────────────────────────────────────
#  QUICK SMOKE-TEST
# ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, pathlib

    # Run from project/ folder
    root = str(pathlib.Path(__file__).parent.parent)  # MAHE_Mobility_Challenge/
    print(f"Dataset root: {root}")

    train_loader, val_loader = get_dataloaders(root, batch_size=2)
    imgs, masks = next(iter(train_loader))
    print(f"Image batch : {imgs.shape}  dtype={imgs.dtype}")
    print(f"Mask  batch : {masks.shape} dtype={masks.dtype}")
    print(f"Mask unique : {masks.unique()}")   # should be [0, 1]
