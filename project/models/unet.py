"""
models/unet.py – Lightweight U-Net from scratch, CPU-optimized.

Architecture:
  Encoder: 3 → 16 → 32 → 64 → 128
  Bottleneck: 128
  Decoder: mirrors encoder with skip connections
  Head: 1×1 conv → binary logit

Total parameters: ~1.0–1.2 M
Designed for 128×256 input.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
#  BUILDING BLOCKS
# ─────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    """
    A single conv block: Conv2d → BatchNorm2d → ReLU.
    This is the fundamental unit of our U-Net.
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    """Two successive ConvBnRelu blocks (standard U-Net pattern)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBnRelu(in_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """DoubleConv followed by MaxPool2d to halve spatial dims."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor):
        skip = self.conv(x)   # keep for skip connection
        down = self.pool(skip)
        return skip, down


class DecoderBlock(nn.Module):
    """
    Up-sample with ConvTranspose2d, concatenate skip, then DoubleConv.
    Using bilinear upsample + conv instead of transposed conv keeps
    parameter count lower and is friendlier on CPU.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        # Combine upsampled features + skip → fuse with DoubleConv
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle size mismatch caused by odd input dimensions
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────
#  FULL U-NET
# ─────────────────────────────────────────────

class SmallUNet(nn.Module):
    """
    Lightweight U-Net for binary drivable-space segmentation.

    Channel progression:
        Encoder: 3 → 16 → 32 → 64 → 128
        Bottleneck: 128 → 128
        Decoder: 128 → 64 → 32 → 16
        Output: 16 → 1 (logit)

    Input  : (B, 3, H, W)
    Output : (B, 1, H, W) – raw logits (use sigmoid for probability)
    """

    def __init__(self, in_channels: int = 3, base_ch: int = 16):
        super().__init__()

        # ── Encoder ──────────────────────────────
        self.enc1 = EncoderBlock(in_channels, base_ch)       # → 16
        self.enc2 = EncoderBlock(base_ch, base_ch * 2)       # → 32
        self.enc3 = EncoderBlock(base_ch * 2, base_ch * 4)   # → 64

        # ── Bottleneck ───────────────────────────
        self.bottleneck = DoubleConv(base_ch * 4, base_ch * 8)  # → 128

        # ── Decoder ──────────────────────────────
        self.dec3 = DecoderBlock(base_ch * 8, base_ch * 4, base_ch * 4)  # 128+64→64
        self.dec2 = DecoderBlock(base_ch * 4, base_ch * 2, base_ch * 2)  # 64+32→32
        self.dec1 = DecoderBlock(base_ch * 2, base_ch, base_ch)           # 32+16→16

        # ── Output head ──────────────────────────
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

        # Weight init
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        # Output logit map
        return self.head(x)


# ─────────────────────────────────────────────
#  PARAMETER COUNT UTILITY
# ─────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = SmallUNet()
    total = count_parameters(model)
    print(f"SmallUNet  |  Trainable parameters: {total:,}")

    # Quick forward pass sanity check
    dummy = torch.randn(2, 3, 128, 256)
    out = model(dummy)
    print(f"Input  : {dummy.shape}")
    print(f"Output : {out.shape}")   # Should be (2, 1, 128, 256)
