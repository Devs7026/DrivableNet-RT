"""
dataset.py – nuScenes Drivable Space Dataset for binary segmentation.

GPU-optimised version (v2.0):
  • pin_memory=True for GPU DataLoader speedup
  • num_workers=2 by default (Kaggle-friendly)
  • persistent_workers when num_workers > 0
  • Richer augmentation: saturation/hue jitter + Gaussian noise
  • Improved heuristic mask: randomised lower_frac + blurred edges
    → prevents the model from just memorising "bottom = drivable"

Strategy
--------
nuScenes-mini contains camera images but no per-pixel drivable-area
masks directly.  We generate binary masks using either:
  1. nuScenes map API (precise, needs devkit) — see _nuscenes_mask()
  2. Improved heuristic fallback (default):
       • Randomised drivable height (35–55%)
       • Trapezoidal road shape narrows toward the horizon
       • Soft Gaussian edge smoothing

Sampling strategy
-----------------
CAM_FRONT only (richest drivable-area content); every-N-th frame
controlled by SAMPLE_STRIDE.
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

IMG_H, IMG_W  = 128, 256          # training resolution
CAMERA_CHANNEL = "CAM_FRONT"     # use front camera only
SAMPLE_STRIDE  = 1               # use every N-th annotated sample

# Heuristic mask: drivable fraction range (randomised per sample during train)
DRIVABLE_LOWER_FRAC_MIN = 0.35
DRIVABLE_LOWER_FRAC_MAX = 0.55
DRIVABLE_LOWER_FRAC     = 0.45   # fixed value used for val / inference

# ImageNet-style normalisation (standard for CNNs trained from scratch too)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

TO_TENSOR = T.ToTensor()
NORMALIZE  = T.Normalize(mean=MEAN, std=STD)


# ─────────────────────────────────────────────
#  MASK GENERATION
# ─────────────────────────────────────────────

def _heuristic_mask(
    h: int,
    w: int,
    lower_frac: float = DRIVABLE_LOWER_FRAC,
    randomise: bool = False,
    trapezoid: bool = True,
) -> np.ndarray:
    """
    Generate an improved heuristic drivable-area mask.

    Improvements over v1:
      • lower_frac can be randomly sampled (randomise=True for train split)
        → prevents the model from memorising a fixed "bottom boundary"
      • Optional trapezoidal shape: road narrows toward the horizon,
        matching real perspective geometry
      • Edges are softened with a tiny Gaussian blur before binarisation

    Args:
        h, w        : image height and width
        lower_frac  : fraction of image height that is "drivable" (fixed mode)
        randomise   : if True, sample lower_frac ~ U(35%, 55%) per call
        trapezoid   : if True, narrow the road polygon toward the top

    Returns:
        uint8 mask (h, w)  — 1 = drivable, 0 = non-drivable
    """
    if randomise:
        lower_frac = random.uniform(DRIVABLE_LOWER_FRAC_MIN, DRIVABLE_LOWER_FRAC_MAX)

    mask = np.zeros((h, w), dtype=np.float32)
    cut  = int(h * (1.0 - lower_frac))   # row where drivable begins

    if trapezoid:
        # Build a trapezoidal mask: full-width at bottom, narrows at the cut row
        for row in range(cut, h):
            # Linear interpolation: at 'cut' → 40% width centred; at bottom → full
            prog  = (row - cut) / max(h - cut, 1)   # 0 at top of drivable, 1 at bottom
            half  = int(w / 2 * (0.40 + 0.60 * prog))
            cx    = w // 2
            left  = max(0, cx - half)
            right = min(w, cx + half)
            mask[row, left:right] = 1.0
    else:
        mask[cut:, :] = 1.0

    # Soft-blend edges with a tiny Gaussian blur, then re-threshold
    mask_pil  = Image.fromarray((mask * 255).astype(np.uint8))
    mask_pil  = mask_pil.filter(ImageFilter.GaussianBlur(radius=3))
    mask_blur = np.array(mask_pil) / 255.0
    # Keep strong drivable core (>0.3) as 1, rest as 0
    return (mask_blur > 0.30).astype(np.uint8)


def _nuscenes_mask(nusc, sample_token: str, cam_channel: str) -> np.ndarray | None:
    """
    Generate a precise drivable-area mask using the nuScenes map API.

    Requires:  pip install nuscenes-devkit pyquaternion opencv-python

    Returns:
        (H_orig, W_orig) uint8 mask  — 1 = drivable, 0 = background
        or None if generation fails.
    """
    try:
        from nuscenes.map_expansion.map_api import NuScenesMap
        from pyquaternion import Quaternion
        import cv2

        sample   = nusc.get("sample", sample_token)
        cam_data = nusc.get("sample_data", sample["data"][cam_channel])
        img_path = os.path.join(nusc.dataroot, cam_data["filename"])

        img  = Image.open(img_path)
        W, H = img.size

        # Camera calibration & ego pose
        cs        = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
        K         = np.array(cs["camera_intrinsic"])
        cam_rot   = Quaternion(cs["rotation"])
        cam_trans = np.array(cs["translation"])

        ep        = nusc.get("ego_pose", cam_data["ego_pose_token"])
        ego_rot   = Quaternion(ep["rotation"])
        ego_trans = np.array(ep["translation"])

        # Load top-down map
        scene    = nusc.get("scene", sample["scene_token"])
        log      = nusc.get("log", scene["log_token"])
        nusc_map = NuScenesMap(dataroot=nusc.dataroot, map_name=log["location"])

        patch_box    = (ego_trans[0], ego_trans[1], 100.0, 100.0)
        map_records  = nusc_map.get_map_mask(patch_box, 0.0, ["drivable_area"], canvas_size=(200, 200))
        drivable_bev = (map_records[0] > 0).astype(np.uint8)

        map_h, map_w = drivable_bev.shape
        scale_x = 100.0 / map_w
        scale_y = 100.0 / map_h

        ys_bev, xs_bev = np.where(drivable_bev > 0)
        if len(xs_bev) == 0:
            return None

        # BEV → world → ego → camera → image
        world_x  = (xs_bev - map_w / 2) * scale_x + ego_trans[0]
        world_y  = (ys_bev - map_h / 2) * scale_y + ego_trans[1]
        world_z  = np.zeros_like(world_x)
        pts_world = np.stack([world_x, world_y, world_z], axis=1)

        pts_ego = (ego_rot.inverse.rotation_matrix @ (pts_world - ego_trans).T).T
        pts_cam = (cam_rot.inverse.rotation_matrix @ (pts_ego - cam_trans).T).T

        front   = pts_cam[:, 2] > 0.1
        pts_cam = pts_cam[front]
        if len(pts_cam) == 0:
            return None

        pts_img = (K @ pts_cam.T).T
        pts_img[:, 0] /= pts_img[:, 2]
        pts_img[:, 1] /= pts_img[:, 2]

        u = np.round(pts_img[:, 0]).astype(int)
        v = np.round(pts_img[:, 1]).astype(int)
        valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v  = u[valid], v[valid]

        mask = np.zeros((H, W), dtype=np.uint8)
        mask[v, u] = 1

        kernel = np.ones((15, 15), np.uint8)
        mask   = cv2.dilate(mask, kernel, iterations=2)
        mask   = cv2.GaussianBlur(mask.astype(np.float32), (11, 11), 0)
        return (mask > 0.3).astype(np.uint8)

    except Exception as e:
        warnings.warn(f"nuScenes map projection failed ({e}). Using heuristic mask.")
        return None


# ─────────────────────────────────────────────
#  COLLECT IMAGE PATHS
# ─────────────────────────────────────────────

def collect_samples(dataroot: str, version: str = "v1.0-mini") -> list[dict]:
    """
    Parse nuScenes JSON metadata to collect (image_path, sample_token) pairs
    for CAM_FRONT key-frames.

    Returns:
        List of dicts with keys: "image_path", "sample_token"
    """
    meta_dir = Path(dataroot) / version

    with open(meta_dir / "sample_data.json") as f:
        sample_data = json.load(f)
    with open(meta_dir / "sample.json") as f:
        sample_table = {s["token"]: s for s in json.load(f)}

    records      = []
    seen_samples = set()

    for sd in sample_data:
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

        records.append({"image_path": str(img_path), "sample_token": sample_token})

    records = records[::SAMPLE_STRIDE]
    print(f"  Loaded {len(records)} CAM_FRONT key-frames (stride={SAMPLE_STRIDE})")
    return records


# ─────────────────────────────────────────────
#  AUGMENTATION HELPERS
# ─────────────────────────────────────────────

def _add_gaussian_noise(image: Image.Image, std: float = 0.03) -> Image.Image:
    """Add tiny random Gaussian noise to simulate sensor variation."""
    arr   = np.array(image).astype(np.float32) / 255.0
    noise = np.random.randn(*arr.shape).astype(np.float32) * std
    arr   = np.clip(arr + noise, 0.0, 1.0)
    return Image.fromarray((arr * 255).astype(np.uint8))


def augment_pair(
    image: Image.Image,
    mask: Image.Image,
    split: Literal["train", "val"] = "train",
):
    """
    Apply lightweight augmentations to an (image, mask) pair.

    Train split augments (in order):
      1. Resize
      2. Random horizontal flip (50%)
      3. Color jitter: brightness / contrast / saturation / hue (50%)
      4. Gaussian noise (30%)
      5. Gaussian blur (20%) – simulates motion blur / fog

    Val/test: only resize.
    """
    if split != "train":
        image = image.resize((IMG_W, IMG_H), Image.BILINEAR)
        mask  = mask.resize((IMG_W, IMG_H), Image.NEAREST)
        return image, mask

    # 1. Resize
    image = image.resize((IMG_W, IMG_H), Image.BILINEAR)
    mask  = mask.resize((IMG_W, IMG_H), Image.NEAREST)

    # 2. Random horizontal flip (consistent for image + mask)
    if random.random() < 0.5:
        image = TF.hflip(image)
        mask  = TF.hflip(mask)

    # 3. Color jitter (image only — mask is binary, unchanged)
    if random.random() < 0.5:
        image = TF.adjust_brightness(image, random.uniform(0.75, 1.25))
    if random.random() < 0.4:
        image = TF.adjust_contrast(image, random.uniform(0.75, 1.25))
    if random.random() < 0.4:
        image = TF.adjust_saturation(image, random.uniform(0.80, 1.20))
    if random.random() < 0.2:
        image = TF.adjust_hue(image, random.uniform(-0.05, 0.05))

    # 4. Gaussian noise (mild, simulates camera sensor noise)
    if random.random() < 0.3:
        image = _add_gaussian_noise(image, std=0.02)

    # 5. Gaussian blur (simulates motion blur / weather effects)
    if random.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(radius=1))

    return image, mask


# ─────────────────────────────────────────────
#  DATASET CLASS
# ─────────────────────────────────────────────

class NuScenesDrivableDataset(Dataset):
    """
    PyTorch Dataset for binary drivable-space segmentation on nuScenes.

    Each item:
      image  – FloatTensor (3, H, W)  – ImageNet-normalised
      mask   – LongTensor  (1, H, W)  – 0=non-drivable, 1=drivable

    Args:
        dataroot          – path to nuScenes root directory
        version           – nuScenes split folder (default "v1.0-mini")
        split             – "train" or "val"
        val_fraction      – fraction reserved for validation
        use_nuscenes_devkit – attempt precise map-projected masks
        nusc              – pre-loaded NuScenes object (avoids reload)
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
        self.dataroot  = dataroot
        self.split     = split
        self.use_ndkit = use_nuscenes_devkit
        self.nusc      = nusc

        all_records = collect_samples(dataroot, version)

        # Deterministic train / val split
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
        rec          = self.records[idx]
        img_path     = rec["image_path"]
        sample_token = rec["sample_token"]

        # Load image
        image          = Image.open(img_path).convert("RGB")
        W_orig, H_orig = image.size

        # Generate mask
        if self.use_ndkit and self.nusc is not None:
            mask_np = _nuscenes_mask(self.nusc, sample_token, CAMERA_CHANNEL)
            if mask_np is None:
                mask_np = _heuristic_mask(H_orig, W_orig, randomise=(self.split == "train"))
        else:
            # Training: randomise mask height so model doesn't memorise the boundary
            mask_np = _heuristic_mask(
                H_orig, W_orig,
                randomise=(self.split == "train"),
                trapezoid=True,
            )

        mask_pil = Image.fromarray(mask_np * 255)   # [0, 255] for PIL ops

        # Augmentation + resize
        image, mask_pil = augment_pair(image, mask_pil, split=self.split)

        # Convert to tensors
        img_tensor   = NORMALIZE(TO_TENSOR(image))           # (3, H, W) float32
        mask_np_sm   = np.array(mask_pil)                    # (H, W)  0 or 255
        mask_binary  = (mask_np_sm > 127).astype(np.int64)  # 0 or 1
        mask_tensor  = torch.from_numpy(mask_binary).unsqueeze(0)  # (1, H, W)

        return img_tensor, mask_tensor


# ─────────────────────────────────────────────
#  DATALOADER FACTORY
# ─────────────────────────────────────────────

def get_dataloaders(
    dataroot: str,
    version: str = "v1.0-mini",
    batch_size: int = 16,
    num_workers: int = 2,        # Kaggle has spare CPU cores; 0 on Windows locally
    val_fraction: float = 0.2,
    use_nuscenes_devkit: bool = False,
    nusc=None,
    pin_memory: bool = None,     # None → auto-detect from CUDA availability
) -> tuple[DataLoader, DataLoader]:
    """
    Create train and validation DataLoaders.

    GPU optimisations:
        pin_memory=True  → ~20% faster host→GPU transfer
        persistent_workers=True → avoids worker re-spawn overhead
        num_workers=2    → parallel data loading on Kaggle

    Args:
        dataroot   – path to nuScenes dataset root
        batch_size – samples per batch (use 8–16 on GPU)
        num_workers – parallel workers (0 on Windows, 2–4 on Linux/Kaggle)
        pin_memory  – True for GPU (auto-detected if None)

    Returns:
        (train_loader, val_loader)
    """
    # Auto-detect pin_memory based on CUDA availability
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    persistent = num_workers > 0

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
        pin_memory=pin_memory,
        persistent_workers=persistent,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    print(f"\n  DataLoaders ready:")
    print(f"    train batches : {len(train_loader)}  (batch_size={batch_size})")
    print(f"    val   batches : {len(val_loader)}")
    print(f"    pin_memory    : {pin_memory}  |  num_workers: {num_workers}")
    return train_loader, val_loader


# ─────────────────────────────────────────────
#  QUICK SMOKE-TEST
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import pathlib

    root = str(pathlib.Path(__file__).parent.parent)
    print(f"Dataset root: {root}")

    train_loader, val_loader = get_dataloaders(root, batch_size=2, num_workers=0)
    imgs, masks = next(iter(train_loader))
    print(f"Image batch : {imgs.shape}   dtype={imgs.dtype}")
    print(f"Mask  batch : {masks.shape}  dtype={masks.dtype}")
    print(f"Mask unique : {masks.unique()}")   # should be [0, 1]
