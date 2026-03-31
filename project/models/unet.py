"""
models/unet.py – Deeper U-Net for GPU-optimized drivable space segmentation.

Architecture (DeeperUNet, base_ch=32):
  Encoder       : 3 → 32 → 64 → 128 → 256
  Bottleneck    : 256  (with Dropout 0.15)
  Decoder       : Bilinear upsample + skip-connection + DoubleConv
                  256 → 128 → 64 → 32
  Output Head   : 32 → 1 (raw logit)

Why deeper?
  • 4× more feature channels vs the old SmallUNet(base_ch=16) → richer
    spatial representation without going over 5 M parameters.
  • Dropout in bottleneck regularises training on a small dataset (~300 imgs).
  • Bilinear upsample avoids the checkerboard artefacts of transposed convs.

Total parameters: ~3.5 M (well under 5 M limit)
Designed for 128×256 input; works at any even resolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
#  BUILDING BLOCKS
# ─────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    """
    Conv2d → BatchNorm2d → ReLU.

    BatchNorm stabilises training and acts as a mild regulariser.
    bias=False because BatchNorm already has a learnable bias term.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    """Two successive ConvBnRelu blocks — the standard U-Net unit."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBnRelu(in_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """DoubleConv → returns (skip, downsampled)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor):
        skip = self.conv(x)   # kept for skip connection
        down = self.pool(skip)
        return skip, down


class DecoderBlock(nn.Module):
    """
    Bilinear upsample → concatenate skip → DoubleConv.

    Why bilinear over ConvTranspose2d?
      • No checkerboard artefacts
      • Fewer parameters
      • Equally expressive after the subsequent DoubleConv
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle size mismatch from odd spatial dimensions
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────
#  FULL U-NET (DEEPER VERSION)
# ─────────────────────────────────────────────

class DeeperUNet(nn.Module):
    """
    Deeper U-Net for GPU-optimized binary drivable-space segmentation.

    Channel progression (base_ch = 32):
      Encoder     : 3 → 32 → 64 → 128 → 256
      Bottleneck  : 256 → 256  (+ Dropout 0.15)
      Decoder     : 256 → 128 → 64 → 32
      Output head : 32 → 1  (raw logit)

    Input  : (B, 3, H, W)
    Output : (B, 1, H, W) — raw logits; apply sigmoid for probabilities.

    Args:
        in_channels : number of input channels (3 for RGB)
        base_ch     : base channel width; doubles at each encoder level
        dropout_p   : dropout probability in bottleneck (0 = disabled)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_ch: int = 32,
        dropout_p: float = 0.15,
    ):
        super().__init__()
        c = base_ch  # shorthand

        # ── Encoder ────────────────────────────────────────────
        self.enc1 = EncoderBlock(in_channels,  c)       # 3  → 32
        self.enc2 = EncoderBlock(c,            c * 2)   # 32 → 64
        self.enc3 = EncoderBlock(c * 2,        c * 4)   # 64 → 128
        self.enc4 = EncoderBlock(c * 4,        c * 8)   # 128→ 256

        # ── Bottleneck ─────────────────────────────────────────
        # Dropout regularises on small datasets; 0.15 is light but effective.
        self.bottleneck = nn.Sequential(
            DoubleConv(c * 8, c * 8),                   # 256 → 256
            nn.Dropout2d(p=dropout_p),                  # channel-wise dropout
        )

        # ── Decoder ────────────────────────────────────────────
        self.dec4 = DecoderBlock(c * 8, c * 8, c * 4)  # 256+256 → 128
        self.dec3 = DecoderBlock(c * 4, c * 4, c * 2)  # 128+128 → 64
        self.dec2 = DecoderBlock(c * 2, c * 2, c)      # 64+64   → 32
        self.dec1 = DecoderBlock(c,     c,     c)       # 32+32   → 32

        # ── Output head ────────────────────────────────────────
        self.head = nn.Conv2d(c, 1, kernel_size=1)

        # Kaiming init for all conv layers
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
        # Encoder: collect skip connections
        s1, x = self.enc1(x)   # s1: (B, 32,  H/1, W/1)
        s2, x = self.enc2(x)   # s2: (B, 64,  H/2, W/2)
        s3, x = self.enc3(x)   # s3: (B, 128, H/4, W/4)
        s4, x = self.enc4(x)   # s4: (B, 256, H/8, W/8)

        # Bottleneck
        x = self.bottleneck(x)  # (B, 256, H/16, W/16)

        # Decoder: upsample + merge skips
        x = self.dec4(x, s4)    # (B, 128, H/8,  W/8)
        x = self.dec3(x, s3)    # (B, 64,  H/4,  W/4)
        x = self.dec2(x, s2)    # (B, 32,  H/2,  W/2)
        x = self.dec1(x, s1)    # (B, 32,  H,    W)

        return self.head(x)     # (B, 1,   H,    W)


# Backward-compatible alias so old scripts (evaluate.py, infer.py) still work
SmallUNet = DeeperUNet


# ─────────────────────────────────────────────
#  PARAMETER COUNT UTILITY
# ─────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    """Return number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
#  QUICK SELF-TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model = DeeperUNet(in_channels=3, base_ch=32)
    total = count_parameters(model)
    print(f"DeeperUNet  |  Trainable parameters: {total:,}")

    # Forward-pass sanity check at training resolution
    dummy = torch.randn(2, 3, 128, 256)
    out   = model(dummy)
    print(f"Input  : {tuple(dummy.shape)}")
    print(f"Output : {tuple(out.shape)}")   # expect (2, 1, 128, 256)
    assert out.shape == (2, 1, 128, 256), "Shape mismatch!"
    print("✓ Forward pass OK")
