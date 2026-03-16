"""MedMNIST DataLoader factory.

Provides ``get_loaders()`` which, given a dataset name registered in
``DATASET_REGISTRY``, returns ready-to-use PyTorch DataLoaders for the
train, val, and (optionally) test splits.
"""

from __future__ import annotations

from typing import Any

import medmnist
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from .registry import DATASET_REGISTRY, DatasetSpec
from .transforms import get_train_transforms, get_val_transforms


def _get_medmnist_class(spec: DatasetSpec) -> type:
    """Dynamically resolve a MedMNIST dataset class from its name."""
    cls = getattr(medmnist, spec.medmnist_class, None)
    if cls is None:
        raise ValueError(
            f"MedMNIST class '{spec.medmnist_class}' not found. "
            f"Available: {[c for c in dir(medmnist) if c[0].isupper()]}"
        )
    return cls


def get_loaders(
    dataset_name: str,
    batch_size: int = 64,
    image_size: int = 224,
    augment: bool = True,
    include_test: bool = False,
    optuna_train_fraction: float = 0.0,
) -> dict[str, Any]:
    """Create DataLoaders for a registered MedMNIST dataset.

    Parameters
    ----------
    dataset_name : str
        Key in ``DATASET_REGISTRY`` (e.g. ``'octmnist'``, ``'pathmnist'``).
    batch_size : int
        Mini-batch size.
    image_size : int
        Spatial size to resize images to (square).
    augment : bool
        Whether to apply data augmentation on the training split.
    include_test : bool
        If ``True``, also return a loader for the full test split.
    optuna_train_fraction : float
        If > 0, create a stratified subset of the training split with this
        fraction of samples and return it as ``"optuna_train"``.  Optuna
        trials will train on this smaller subset instead of the full training
        set, keeping the remaining 80% for final training.

    Returns
    -------
    dict
        Keys: ``"train"``, ``"val"``, (optionally ``"test"``), 
        ``"spec"`` (the :class:`DatasetSpec` for this dataset).

    Example
    -------
    >>> loaders = get_loaders("octmnist", batch_size=64, image_size=128)
    >>> train_loader = loaders["train"]
    >>> spec = loaders["spec"]
    >>> print(spec.num_classes)
    4
    """
    if dataset_name not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {list(DATASET_REGISTRY.keys())}"
        )

    spec = DATASET_REGISTRY[dataset_name]
    ds_cls = _get_medmnist_class(spec)

    # --- Transforms ---
    train_tf = get_train_transforms(image_size, spec.in_channels) if augment else \
               get_val_transforms(image_size, spec.in_channels)
    val_tf = get_val_transforms(image_size, spec.in_channels)

    # --- Datasets ---
    train_ds = ds_cls(split="train", download=True, size=image_size, transform=train_tf)
    val_ds = ds_cls(split="val", download=True, size=image_size, transform=val_tf)

    split_seed = 42
    result: dict[str, Any] = {
        "train": DataLoader(train_ds, shuffle=True, drop_last=True, batch_size=batch_size),
        "val": DataLoader(val_ds, shuffle=False, batch_size=batch_size*2),
        "spec": spec,
        "split_meta": {
            "dataset": dataset_name,
            "train_size_total": len(train_ds),
            "train_size_used": len(train_ds),
            "val_size": len(val_ds),
            "optuna_train_fraction": float(optuna_train_fraction),
            "split_seed": split_seed,
            "used_subset_for_optuna": False,
        },
    }

    if include_test:
        test_ds = ds_cls(split="test", download=True, size=image_size, transform=val_tf)
        result["test"] = DataLoader(test_ds, shuffle=False, batch_size=batch_size*2)
        result["split_meta"]["test_size"] = len(test_ds)

    if optuna_train_fraction > 0:
        labels = np.array([int(train_ds[i][1].squeeze()) for i in range(len(train_ds))])
        indices = np.arange(len(train_ds))
        optuna_indices, _ = train_test_split(
            indices,
            train_size=optuna_train_fraction,
            stratify=labels,
            random_state=split_seed,
        )
        print(f"Optuna train subset size: {len(optuna_indices)}")
        optuna_subset = Subset(train_ds, optuna_indices)
        result["train"] = DataLoader(
            optuna_subset, shuffle=True, drop_last=True, batch_size=batch_size
        )
        result["split_meta"]["train_size_used"] = len(optuna_indices)
        result["split_meta"]["used_subset_for_optuna"] = True

    return result
