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
    stage_blocks : tuple[int, ...]
        Number of blocks in each of the 4 fixed stages.
        The first block of every stage uses stride=2 (downsampling); the rest use stride=1.
    base_channels : int
        Number of channels in the first stage. Options: 32, 48, 64.
    channel_growth : float
        Multiplicative channel growth per stage: ``channels[i] = base_channels * growth^i``.
    kernel_size : int
        Convolution kernel size (shared across all blocks).
    block_type : str
        Type of block to use throughout the network.
    dropout_rate : float
        Dropout probability before the classification head. Range: 0.0–0.3.

    Notes
    -----
    * `in_channels` and `num_classes` are **not** part of this config
      because they are dataset-dependent and provided at build time.

    Example
    -------
    >>> cfg = ArchitectureConfig(
    ...     stage_blocks=(1, 2, 2, 1),
    ...     base_channels=32,
    ...     channel_growth=2.0,
    ...     kernel_size=3,
    ...     block_type='residual',
    ...     dropout_rate=0.2,
    ... )
    >>> cfg_dict = cfg.to_dict()
    >>> cfg_json = cfg.to_json("config.json")
    """

    stage_blocks: tuple[int, ...]
    base_channels: int
    channel_growth: float
    kernel_size: int
    block_type: str
    dropout_rate: float

    def to_dict(self) -> dict:
        """Serialize config to a plain dictionary."""
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        """Save config to a JSON file"""
        path = Path(path)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> ArchitectureConfig:
        """Build a config from a plain dictionary.

        Accepts either an explicit ``stage_blocks`` tuple or flattened keys
        like ``blocks_s0``, ``blocks_s1``, and so on.
        """
        data = dict(data)

        stage_blocks = data.pop("stage_blocks", None)
        if stage_blocks is None:
            stage_blocks = ()
            for i in range(100):
                n_blocks = data.pop(f"blocks_s{i}", 0)
                if n_blocks == 0:
                    break
                stage_blocks = stage_blocks + (n_blocks,)
        else:
            stage_blocks = tuple(stage_blocks)

        return cls(stage_blocks=stage_blocks, **data)


    @classmethod
    def from_json(cls, path: str | Path) -> ArchitectureConfig:
        """Load config from a JSON file."""
        path = Path(path)
        with open(path, "r") as f:
            data = json.load(f)
            data = data["best_trial"]["params"]
        
        # Extract stage_blocks from individual keys like "blocks_s0", "blocks_s1", ...
        stage_blocks = ()
        for i in range(100):
            n_blocks = data.pop(f"blocks_s{i}", 0) 
            if n_blocks == 0:
                break  # Stop if no more stage blocks are found
            else:
                stage_blocks = stage_blocks + (n_blocks,)

        return cls(stage_blocks=stage_blocks, **data)
