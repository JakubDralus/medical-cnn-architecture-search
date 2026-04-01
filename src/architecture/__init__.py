"""Architecture module: config, blocks, model builder, and pretrained references."""

from .blocks import (
    BLOCK_REGISTRY,
    ResCBAMBlock,
    ChannelAttention,
    PlainBlock,
    ResidualBlock,
    ResSEBlock,
    SpatialAttention,
    SqueezeExcitation,
)
from .builder import build_custom_model
from .config import ArchitectureConfig

__all__ = [
    "ArchitectureConfig",
    "PlainBlock",
    "ResidualBlock",
    "ResSEBlock",
    "SqueezeExcitation",
    "ResCBAMBlock",
    "ChannelAttention",
    "SpatialAttention",
    "BLOCK_REGISTRY",
    "build_custom_model",
]
