"""Model builder — constructs a CNN from ArchitectureConfig.

The builder takes an immutable configuration and produces a concrete
PyTorch model, handling all the architectural details like stem,
stages, and head.
"""

from __future__ import annotations

import torch.nn as nn

from .blocks import BLOCK_REGISTRY
from .config import ArchitectureConfig


def _make_divisible(v, divisor, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def build_custom_model(
    config: ArchitectureConfig,
    in_channels: int = 3,
    num_classes: int = 4,
    max_channels: int = 1024,
) -> nn.Module:
    """Build a custom CNN model from an ArchitectureConfig.

    The architecture consists of:
    1. **Stem**: Large-kernel conv (7×7, stride=2) + BN + ReLU + MaxPool
    2. **Stages**: Sequence of repetitions of the selected block type,
       with downsampling (stride=2) at the first block of each stage.
       Channel growth: ``channels[i] = min(base * growth^i, max_channels)``
    3. **Head**: Pool2d + Flatten + Dropout + Linear

    Parameters
    ----------
    config : ArchitectureConfig
        Hyperparameter configuration (num_blocks, base_channels, growth,
        kernel_size, block_type, dropout_rate).
    in_channels : int, optional
        Number of input channels (default: 3 for RGB or converted grayscale).
    num_classes : int, optional
        Number of output classes
    max_channels : int, optional
        Cap on the maximum number of channels per stage to prevent
        parameter explosion

    Returns
    -------
    nn.Module
        A compiled PyTorch model ready for training.

    Example
    -------
    >>> from .config import ArchitectureConfig
    >>> cfg = ArchitectureConfig(
    ...     stage_blocks=(1, 2, 2, 1),
    ...     base_channels=32,
    ...     channel_growth=2.0,
    ...     kernel_size=3,
    ...     block_type='residual',
    ...     dropout_rate=0.2,
    ... )
    >>> model = build_custom_model(cfg, in_channels=3, num_classes=4)
    >>> print(model)
    """

    # Get the block class from registry
    if config.block_type not in BLOCK_REGISTRY:
        raise ValueError(
            f"Unknown block_type '{config.block_type}'. "
            f"Available: {list(BLOCK_REGISTRY.keys())}"
        )
    BlockClass = BLOCK_REGISTRY[config.block_type]

    # --- 1. Stem Layer ---
    layers = []
    layers.append(
        nn.Conv2d(
            in_channels,
            config.base_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
    )
    layers.append(nn.BatchNorm2d(config.base_channels))
    layers.append(nn.ReLU(inplace=True))
    layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    # --- 2. Stages ---
    in_ch = config.base_channels
    for stage_idx, n_blocks in enumerate(config.stage_blocks):
        # Compute output channels for this stage
        raw_out = config.base_channels * (config.channel_growth ** stage_idx)
        out_ch = min(_make_divisible(raw_out, divisor=8), max_channels)

        # First block: stride=2 for spatial downsampling
        layers.append(
            BlockClass(in_ch, out_ch, kernel_size=config.kernel_size, stride=2)
        )
        # Remaining blocks in this stage: stride=1 (same spatial resolution)
        for _ in range(n_blocks - 1):
            layers.append(
                BlockClass(out_ch, out_ch, kernel_size=config.kernel_size, stride=1)
            )

        in_ch = out_ch

    # --- 3. Head: Global average pooling + classification layer ---
    layers.append(nn.AdaptiveAvgPool2d(1))
    layers.append(nn.Flatten())
    
    if config.dropout_rate > 0:
        layers.append(nn.Dropout(config.dropout_rate))
        
    layers.append(nn.Linear(in_ch, num_classes))

    model = nn.Sequential(*layers)
    return model
