"""Architecture module: config, blocks, model builder, and pretrained references."""

from .blocks import (
    BLOCK_REGISTRY,
    CBAMBlock,
    ChannelAttention,
    PlainBlock,
    ResidualBlock,
    SEBlock,
    SpatialAttention,
    SqueezeExcitation,
)
from .builder import build_custom_model
from .config import ArchitectureConfig
from .reference import REFERENCE_MODELS, build_reference_model

__all__ = [
    "ArchitectureConfig",
    "PlainBlock",
    "ResidualBlock",
    "SEBlock",
    "SqueezeExcitation",
    "CBAMBlock",
    "ChannelAttention",
    "SpatialAttention",
    "BLOCK_REGISTRY",
    "build_custom_model",
    "build_reference_model",
    "REFERENCE_MODELS",
]
