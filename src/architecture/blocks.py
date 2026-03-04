"""Residual and attention-based building blocks for custom CNNs.

This module defines reusable block types that can be composed into larger networks.
All blocks share a consistent interface for compatibility with the builder.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Base Block Interface
# ---------------------------------------------------------------------------


class BaseBlock(nn.Module):
    """Abstract base for all block types (for documentation purposes).

    All blocks should implement::

        __init__(self, in_channels, out_channels, kernel_size, stride=1)
        forward(self, x) -> Tensor
    """

    pass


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
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2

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
        x ──→ 1×1 conv (if needed) ──→ +
        │                              ↑
        └─→ PlainBlock (ConvBNReLU²) ──┘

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

        self.main = PlainBlock(in_channels, out_channels, kernel_size, stride)

        # Skip connection: if channels or stride differ, use 1×1 conv
        self.isSkip = in_channels != out_channels or stride > 1
        if self.isSkip:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main_out = self.main(x)
        skip_out = self.skip(x) if self.isSkip else x
        out = main_out + skip_out
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# SEBlock: Squeeze-and-Excitation attention
# ---------------------------------------------------------------------------


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation (SE) attention module.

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


class SEBlock(nn.Module):
    """Residual block with Squeeze-and-Excitation attention.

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

        self.main = PlainBlock(in_channels, out_channels, kernel_size, stride)
        self.se = SqueezeExcitation(out_channels, reduction)

        # Skip connection: 1×1 conv if dimensions or stride differ
        self.isSkip = in_channels != out_channels or stride > 1
        if self.isSkip:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Main branch
        main_out = self.main(x)
        # Apply SE before skip connection
        main_out = self.se(main_out)
        # Skip connection
        skip_out = self.skip(x) if self.isSkip else x
        # Addition and final ReLU
        out = main_out + skip_out
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# CBAMBlock: Channel and Spatial Attention
# ---------------------------------------------------------------------------


class ChannelAttention(nn.Module):
    """Channel attention module (from CBAM paper).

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
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.fc(x)
        scale = torch.sigmoid(avg)
        return x * scale


class SpatialAttention(nn.Module):
    """Spatial attention module (from CBAM paper).

    Parameters
    ----------
    kernel_size : int, optional
        Kernel size for the depthwise convolution (default: 7).
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size,
            padding=padding,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel: max and mean pooling
        max_pool = torch.amax(x, dim=1, keepdim=True)
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        concat = torch.cat([max_pool, avg_pool], dim=1)

        scale = torch.sigmoid(self.conv(concat))
        return x * scale


class CBAMBlock(nn.Module):
    """Residual block with Convolutional Block Attention Module (CBAM).

    CBAM attention (Channel + Spatial) is applied to the main branch
    BEFORE the skip connection is added, following the original paper design.

    Structure:
        x ──→ PlainBlock → Channel Attention → Spatial Attention ──→ +
        │                                                             ↑
        └─────────────── 1×1 conv (if needed) ──────────────────────┘
        ↓
        ReLU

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

        self.main = PlainBlock(in_channels, out_channels, kernel_size, stride)
        self.channel_attn = ChannelAttention(out_channels, reduction)
        self.spatial_attn = SpatialAttention(spatial_kernel)

        # Skip connection: 1×1 conv if dimensions or stride differ
        self.isSkip = in_channels != out_channels or stride > 1
        if self.isSkip:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Main branch
        main_out = self.main(x)
        # Apply CBAM attention before skip connection
        main_out = self.channel_attn(main_out)
        main_out = self.spatial_attn(main_out)
        # Skip connection
        skip_out = self.skip(x) if self.isSkip else x
        # Addition and final ReLU
        out = main_out + skip_out
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# Block Registry
# ---------------------------------------------------------------------------

BLOCK_REGISTRY: dict[str, type] = {
    "plain": PlainBlock,
    "residual": ResidualBlock,
    "se": SEBlock,
    "cbam": CBAMBlock,
}
