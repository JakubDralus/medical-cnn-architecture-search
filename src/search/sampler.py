"""Optuna trial → ArchitectureConfig mapping."""

from __future__ import annotations

import optuna

from ..architecture.config import ArchitectureConfig


def sample_architecture(trial: optuna.Trial) -> ArchitectureConfig:
    """Sample an architecture configuration from the Optuna search space."""
    
    num_blocks = trial.suggest_int("num_blocks", 3, 6)
    base_channels = trial.suggest_categorical("base_channels", [16, 32, 48, 64])
    channel_growth = trial.suggest_categorical("channel_growth", [1.0, 1.5, 2.0, 2.5])
    kernel_size = trial.suggest_categorical("kernel_size", [3, 5])
    block_type = trial.suggest_categorical("block_type", ["plain", "residual", "se", "cbam"])
    dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.5, step=0.05)

    return ArchitectureConfig(
        num_blocks=num_blocks,
        base_channels=base_channels,
        channel_growth=channel_growth,
        kernel_size=kernel_size,
        block_type=block_type,
        dropout_rate=dropout_rate,
    )
