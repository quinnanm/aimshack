"""
models.py
=========
Network architectures for depth image completion.

All models share the same interface:
    input  : (B, 2, H, W) — [normalised_depth, mask]
    output : (B, 1, H, W) — predicted normalised depth in (0, 1) for ALL cells

To try a different architecture, change the MODEL_NAME in train.py.
Add new architectures here following the same input/output contract.

Available models:
    'unet_small'   — lightweight U-Net (default, good starting point)
    'simple_cnn'   — plain conv stack, no skip connections (faster, weaker)
    'unet_deep'    — deeper U-Net with more channels (slower, more capacity)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Building blocks
# =============================================================================

class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    """Conv x2 -> MaxPool."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBnRelu(in_ch,  out_ch),
            ConvBnRelu(out_ch, out_ch),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        return self.pool(skip), skip


class UpBlock(nn.Module):
    """Bilinear upsample -> concat skip -> Conv x2."""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(
            ConvBnRelu(in_ch + skip_ch, out_ch),
            ConvBnRelu(out_ch,          out_ch),
        )

    def forward(self, x, skip):
        x = self.up(x)
        # Pad if spatial dims don't match (can happen with odd input sizes)
        dh = skip.shape[2] - x.shape[2]
        dw = skip.shape[3] - x.shape[3]
        if dh > 0 or dw > 0:
            x = F.pad(x, [0, dw, 0, dh])
        return self.conv(torch.cat([x, skip], dim=1))


# =============================================================================
# Model 1: simple_cnn
# Plain convolutional stack — no skip connections, fast to train.
# Good sanity-check baseline before trying U-Net.
# =============================================================================

class SimpleCNN(nn.Module):
    """
    Plain encoder-decoder with no skip connections.
    Fast to train; limited at recovering fine spatial detail.
    """
    def __init__(self, in_ch: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBnRelu(in_ch, 32),
            ConvBnRelu(32,    32),
            nn.MaxPool2d(2),
            ConvBnRelu(32,    64),
            ConvBnRelu(64,    64),
            nn.MaxPool2d(2),
            ConvBnRelu(64,    128),
            ConvBnRelu(128,   128),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBnRelu(128, 64),
            ConvBnRelu(64,  64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBnRelu(64,  32),
            ConvBnRelu(32,  32),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),   # constrains output to (0, 1) matching normalised target
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


# =============================================================================
# Model 2: unet_small  (default)
# Lightweight U-Net with skip connections.
# Better spatial detail than SimpleCNN with modest compute cost.
# =============================================================================

class UNetSmall(nn.Module):
    """
    Lightweight U-Net (3 down/up levels, 32-64-128 channels).
    Default architecture — good balance of quality and speed.
    """
    def __init__(self, in_ch: int = 2):
        super().__init__()
        self.down1  = DownBlock(in_ch, 32)
        self.down2  = DownBlock(32,    64)
        self.down3  = DownBlock(64,    128)
        self.bridge = nn.Sequential(
            ConvBnRelu(128, 256),
            ConvBnRelu(256, 256),
        )
        self.up3    = UpBlock(256, 128, 128)
        self.up2    = UpBlock(128, 64,  64)
        self.up1    = UpBlock(64,  32,  32)
        self.head   = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x, s1 = self.down1(x)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        x      = self.bridge(x)
        x      = self.up3(x, s3)
        x      = self.up2(x, s2)
        x      = self.up1(x, s1)
        return self.head(x)


# =============================================================================
# Model 3: unet_deep
# Deeper U-Net with more channels — more capacity for complex scenes.
# Slower to train; worth trying if unet_small underfits.
# =============================================================================

class UNetDeep(nn.Module):
    """
    Deeper U-Net (4 down/up levels, 64-128-256-512 channels).
    More capacity than UNetSmall; may overfit on a single scene
    unless augmentation is used.
    """
    def __init__(self, in_ch: int = 2):
        super().__init__()
        self.down1  = DownBlock(in_ch, 64)
        self.down2  = DownBlock(64,    128)
        self.down3  = DownBlock(128,   256)
        self.down4  = DownBlock(256,   512)
        self.bridge = nn.Sequential(
            ConvBnRelu(512, 1024),
            ConvBnRelu(1024, 1024),
        )
        self.up4    = UpBlock(1024, 512, 512)
        self.up3    = UpBlock(512,  256, 256)
        self.up2    = UpBlock(256,  128, 128)
        self.up1    = UpBlock(128,  64,  64)
        self.head   = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x, s1 = self.down1(x)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        x, s4 = self.down4(x)
        x      = self.bridge(x)
        x      = self.up4(x, s4)
        x      = self.up3(x, s3)
        x      = self.up2(x, s2)
        x      = self.up1(x, s1)
        return self.head(x)


# =============================================================================
# Registry — add new models here
# =============================================================================

MODELS = {
    "simple_cnn": SimpleCNN,
    "unet_small": UNetSmall,
    "unet_deep":  UNetDeep,
}


def get_model(name: str, **kwargs) -> nn.Module:
    """
    Instantiate a model by name.

    Parameters
    ----------
    name : str — one of 'simple_cnn', 'unet_small', 'unet_deep'
    **kwargs   — passed to the model constructor

    Returns
    -------
    model : nn.Module
    """
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODELS)}")
    model = MODELS[name](**kwargs)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {name}  ({n_params:,} trainable parameters)")
    return model
