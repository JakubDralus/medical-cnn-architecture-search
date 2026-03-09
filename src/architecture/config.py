"""Architecture configuration — the searchable hyperparameter space.

The `ArchitectureConfig` dataclass holds all CNN design choices
(number of blocks, channel growth, block type, etc.) and is serialized
to JSON for trial logging and final training.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ArchitectureConfig:
    """Immutable CNN architecture configuration.

    Attributes
    ----------
    num_blocks : int
        Number of stages (convolutional blocks). Range: 3–6.
    base_channels : int
        Number of channels in the first block. Range: 16–64 (step 16).
    channel_growth : float
        Multiplicative growth per stage: ``channels[i] = base_channels * growth^i``.
        Range: 1.5, 2.0, 2.5.
    kernel_size : int
        Convolution kernel size (shared across all blocks). Range: 3, 5.
    block_type : str
        Type of block to use throughout the network.
        Options: ``'plain'``, ``'residual'``, ``'se'`` (Squeeze-Excitation),
        ``'cbam'`` (Convolutional Block Attention Module).
    dropout_rate : float
        Dropout probability before the classification head. Range: 0.0–0.5.

    Notes
    -----
    * `in_channels` and `num_classes` are **not** part of this config
      because they are dataset-dependent and provided at build time.
    * To serialize/deserialize: use `to_json()`, `from_json()`, `to_dict()`, `from_dict()`.

    Example
    -------
    >>> cfg = ArchitectureConfig(
    ...     num_blocks=4,
    ...     base_channels=32,
    ...     channel_growth=2.0,
    ...     kernel_size=3,
    ...     block_type='residual',
    ...     dropout_rate=0.2,
    ... )
    >>> cfg_dict = cfg.to_dict()
    >>> cfg_json = cfg.to_json("config.json")
    >>> cfg_loaded = ArchitectureConfig.from_json("config.json")
    """

    num_blocks: int
    base_channels: int
    channel_growth: float
    # kernel_size: int
    block_type: str
    dropout_rate: float

    def to_dict(self) -> dict:
        """Serialize config to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ArchitectureConfig:
        """Deserialize config from a dictionary."""
        return cls(**d)

    def to_json(self, path: str | Path) -> None:
        """Save config to a JSON file"""
        path = Path(path)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> ArchitectureConfig:
        """Load config from a JSON file"""
        path = Path(path)
        with open(path) as f:
            d = json.load(f)
        return cls.from_dict(d)
