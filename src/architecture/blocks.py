"""Residual and attention-based building blocks for custom CNNs.

This module defines reusable block types that can be composed into larger networks.
All blocks share a consistent interface for compatibility with the builder.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# PlainBlock: Two convolutions with batch norm and ReLU
# ---------------------------------------------------------------------------


class PlainBlock(nn.Module):
    """Two-layer convolution block without skip connections.

    Structure:
        Conv2d → BN → ReLU → Conv2d → BN → ReLU

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size (odd, e.g., 3 or 5).
    stride : int, optional
        Stride for the first convolution (default: 1).
    final_relu : bool, optional
        If True (default), apply a final ReLU after the second BatchNorm.
        Set to False when this block is used as the main branch of a
        residual/attention block so the final activation is applied after
        the residual addition (preferred for SE/CBAM designs).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        final_relu: bool = True,
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.final_relu = final_relu

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        if self.final_relu:
            out = self.relu(out)

        return out


# ---------------------------------------------------------------------------
# ResidualBlock: PlainBlock + skip connection
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    """Residual block with optional 1×1 conv for skip connection.

    If `in_channels != out_channels` or `stride > 1`, applies a 1×1 conv
    on the skip path to match dimensions.

    Structure:
    ```
        x ─→ PlainBlock (ConvBNReLU²) ──→ +
        │                                 ↑
        └─→ 1×1 conv (if needed) ─────────┘
    ```
    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size (odd, e.g., 3 or 5).
    stride : int, optional
        Stride for the first convolution (default: 1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
    ):
        super().__init__()

        self.main = PlainBlock(in_channels, out_channels, kernel_size, stride, final_relu=False)

        # if channels or stride differ, use 1×1 conv for skip connection
        self.isDownsample = in_channels != out_channels or stride > 1
        if self.isDownsample:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)
        
        # A dummy layer specifically for Grad-CAM
        self.pre_relu_features = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main_out = self.main(x)
        skip_out = self.skip(x) if self.isDownsample else x
        out = main_out + skip_out
        out = self.pre_relu_features(out)
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# SEBlock: Squeeze-and-Excitation attention
# ---------------------------------------------------------------------------


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation (SE) attention module.
    https://arxiv.org/abs/1709.01507

    Learns channel-wise recalibration weights.

    Parameters
    ----------
    channels : int
        Number of input channels.
    reduction : int, optional
        Reduction ratio for the bottleneck (default: 16).
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x)
        return x * scale


class ResSEBlock(nn.Module):
    """Residual block with Squeeze-and-Excitation attention. "SEResNet module"
    https://arxiv.org/abs/1709.01507

    SE attention is applied to the main branch BEFORE the skip connection
    is added, following the original SE-Net paper design.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size (odd, e.g., 3 or 5).
    stride : int, optional
        Stride for the first convolution (default: 1).
    reduction : int, optional
        SE reduction ratio (default: 16).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        reduction: int = 16,
    ):
        super().__init__()

        self.main = PlainBlock(in_channels, out_channels, kernel_size, stride, final_relu=False)
        self.se = SqueezeExcitation(out_channels, reduction)

        # if channels or stride differ, use 1×1 conv for skip connection
        self.isDownsample = in_channels != out_channels or stride > 1
        if self.isDownsample:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)
        
        # A dummy layer specifically for Grad-CAM
        self.pre_relu_features = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Main branch
        main_out = self.main(x)
        # Apply SE before skip connection
        main_out = self.se(main_out)
        # Skip connection
        skip_out = self.skip(x) if self.isDownsample else x
        # Addition and final ReLU
        out = main_out + skip_out
        out = self.pre_relu_features(out)
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# CBAMBlock: Channel and Spatial Attention
# ---------------------------------------------------------------------------


class ChannelAttention(nn.Module):
    """Channel attention module (from CBAM paper).
    https://arxiv.org/abs/1807.06521

    Parameters
    ----------
    channels : int
        Number of input channels.
    reduction : int, optional
        Reduction ratio (default: 16).
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # Shared MLP (weights are shared between avg and max paths)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, reduced, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        scale = torch.sigmoid(avg_out + max_out)
        return x * scale


class SpatialAttention(nn.Module):
    """Spatial attention module (from CBAM paper).
    https://arxiv.org/abs/1807.06521

    Parameters
    ----------
    kernel_size : int, optional
        Kernel size for the depthwise convolution (default: 7).
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel: max and mean pooling
        max_pool = torch.amax(x, dim=1, keepdim=True)
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        concat = torch.cat([max_pool, avg_pool], dim=1)

        scale = torch.sigmoid(self.conv(concat))
        return x * scale


class ResCBAMBlock(nn.Module):
    """Residual block with Convolutional Block Attention Module (CBAM).
    https://arxiv.org/abs/1807.06521

    CBAM attention (Channel + Spatial) is applied to the main branch
    BEFORE the skip connection is added, following the original ResBlock + CBAM design.

    Structure:
    ```
        x ──→ PlainBlock → Channel Attention → Spatial Attention ──→ +
        │                                                           ↑
        └─────────────── 1×1 conv (if needed) ──────────────────────┘
    ```
    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size
    stride : int, optional
        Stride for the first convolution (default: 1).
    reduction : int, optional
        Channel attention reduction ratio (default: 16).
    spatial_kernel : int, optional
        Spatial attention kernel size (default: 7).
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        reduction: int = 16,
        spatial_kernel: int = 7,
    ):
        super().__init__()

        self.main = PlainBlock(in_channels, out_channels, kernel_size, stride, final_relu=False)
        self.channel_attn = ChannelAttention(out_channels, reduction)
        self.spatial_attn = SpatialAttention(spatial_kernel)

        # if channels or stride differ, use 1×1 conv for skip connection
        self.isDownsample = in_channels != out_channels or stride > 1
        if self.isDownsample:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)
        
        # A dummy layer specifically for Grad-CAM
        self.pre_relu_features = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Main branch
        main_out = self.main(x)
        # Apply CBAM attention before skip connection
        main_out = self.channel_attn(main_out)
        main_out = self.spatial_attn(main_out)
        # Skip connection
        skip_out = self.skip(x) if self.isDownsample else x
        # Addition
        out = main_out + skip_out
        
        # Store pre-ReLU features for Grad-CAM visualization
        out = self.pre_relu_features(out)
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# Block Registry
# ---------------------------------------------------------------------------

BLOCK_REGISTRY: dict[str, type] = {
    "plain": PlainBlock,
    "residual": ResidualBlock,
    "se": ResSEBlock,
    "cbam": ResCBAMBlock,
}
