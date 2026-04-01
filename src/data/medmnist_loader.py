"""MedMNIST DataLoader factory.

Provides ``get_loaders()`` which, given a dataset name registered in
``DATASET_REGISTRY``, returns ready-to-use PyTorch DataLoaders for the
train, val, and (optionally) test splits.
"""

from __future__ import annotations

from typing import Any

import medmnist
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from .registry import DATASET_REGISTRY, DatasetSpec
from .transforms import get_train_transforms, get_val_transforms


def _get_dataset_labels(dataset: Any, dataset_spec: DatasetSpec) -> np.ndarray:
    """Return labels in a shape suitable for stratified split logic."""
    if not hasattr(dataset, "labels"):
        raise ValueError("Dataset does not expose 'labels'; cannot create stratified subset.")

    labels = np.asarray(dataset.labels)
    
    if dataset_spec.task_type == "multi-label":
        if labels.ndim == 1:
            labels = labels.reshape(-1, 1)
        return labels

    return labels.squeeze()


def _split_train_indices(
    labels: np.ndarray,
    dataset_spec: DatasetSpec,
    train_fraction: float,
    split_seed: int,
) -> np.ndarray:
    """Create stratified train indices for Optuna subset training.

    Uses:
    - ``train_test_split(..., stratify=...)`` for multi-class
    - ``iterative_train_test_split`` for multi-label
    """
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"optuna_train_fraction must be in (0, 1), got {train_fraction}.")

    indices = np.arange(len(labels), dtype=np.int64)

    if dataset_spec.task_type == "multi-label":
        from skmultilearn.model_selection import iterative_train_test_split

        # Shuffle first for reproducibility with split_seed and to avoid order bias.
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(len(indices))
        shuffled_indices = indices[perm]
        shuffled_labels = labels[perm]

        x_subset, _, _, _ = iterative_train_test_split(
            shuffled_indices.reshape(-1, 1),
            shuffled_labels,
            test_size=1.0 - train_fraction,
        )
        return x_subset.reshape(-1).astype(np.int64)

    split_indices, _ = train_test_split(
        indices,
        train_size=train_fraction,
        stratify=labels,
        random_state=split_seed,
    )
    return split_indices.astype(np.int64)


def _compute_loss_weights(dataset: Any, dataset_spec: DatasetSpec) -> torch.Tensor | None:
    """Compute class weights for CE or positive weights for BCE."""
    if not hasattr(dataset, "labels"):
        print("Warning: Dataset does not have 'labels' attribute, cannot compute loss weights.")
        return None
    
    labels = dataset.labels
    
    if dataset_spec.loss_type == "cross_entropy":
        labels = labels.squeeze()
        class_counts = np.bincount(labels, minlength=dataset_spec.num_classes)
        class_counts = np.maximum(class_counts, 1)  # avoid div by zero
        total_samples = len(labels)
        class_weights = total_samples / (dataset_spec.num_classes * class_counts)
        return torch.tensor(class_weights, dtype=torch.float32)
    else:  # BCE
        if labels.ndim == 1:
            labels = labels.reshape(-1, 1)
        pos_counts = labels.sum(axis=0)
        neg_counts = len(labels) - pos_counts
        pos_counts = np.maximum(pos_counts, 1)  # avoid div by zero
        pos_weights = neg_counts / pos_counts
        return torch.tensor(pos_weights, dtype=torch.float32)


def _get_medmnist_class(dataset_spec: DatasetSpec) -> type:
    """Dynamically resolve a MedMNIST dataset class from its name."""
    cls = getattr(medmnist, dataset_spec.medmnist_class, None)
    if cls is None:
        raise ValueError(
            f"MedMNIST class '{dataset_spec.medmnist_class}' not found. "
            f"Available: {[c for c in dir(medmnist) if c[0].isupper()]}"
        )
    return cls


def get_loaders(
    dataset_name: str,
    batch_size: int = 64,
    image_size: int = 224,
    original_image_size: int = 128,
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
        ``"dataset"`` (the :class:`DatasetSpec` for this dataset).

    Example
    -------
    >>> loaders = get_loaders("octmnist", batch_size=64, image_size=128)
    >>> train_loader = loaders["train"]
    >>> dataset = loaders["dataset"]
    >>> print(dataset.num_classes)
    4
    """
    if dataset_name not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {list(DATASET_REGISTRY.keys())}"
        )

    dataset = DATASET_REGISTRY[dataset_name]
    DatasetClass: type = _get_medmnist_class(dataset)

    # --- Transforms ---
    train_tf = get_train_transforms(image_size, dataset.in_channels) if augment else \
               get_val_transforms(image_size, dataset.in_channels)
    val_tf = get_val_transforms(image_size, dataset.in_channels)

    # --- Datasets ---
    train_ds = DatasetClass(split="train", download=True, size=original_image_size, transform=train_tf)
    val_ds = DatasetClass(split="val", download=True, size=original_image_size, transform=val_tf)

    split_seed = 42
    result: dict[str, Any] = {
        "train": DataLoader(train_ds, shuffle=True, drop_last=True, batch_size=batch_size),
        "val": DataLoader(val_ds, shuffle=False, batch_size=batch_size*2),
        "dataset": dataset,
        "loss_weights": _compute_loss_weights(train_ds, dataset) if dataset.use_loss_weights else None,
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
        test_ds = DatasetClass(split="test", download=True, size=original_image_size, transform=val_tf)
        result["test"] = DataLoader(test_ds, shuffle=False, batch_size=batch_size*2)
        result["split_meta"]["test_size"] = len(test_ds)

    if optuna_train_fraction > 0:
        labels = _get_dataset_labels(train_ds, dataset)
        optuna_indices = _split_train_indices(
            labels=labels,
            dataset_spec=dataset,
            train_fraction=optuna_train_fraction,
            split_seed=split_seed,
        )
        print(f"Optuna train subset size: {len(optuna_indices)}")

        train_ds.imgs = np.asarray(train_ds.imgs)[optuna_indices].copy()
        train_ds.labels = np.asarray(train_ds.labels)[optuna_indices].copy()

        # Keep MedMNIST internal metadata consistent with the reduced split.
        train_ds.info["n_samples"][train_ds.split] = int(train_ds.imgs.shape[0])
        
        result["train"] = DataLoader(
            train_ds, shuffle=True, drop_last=True, batch_size=batch_size
        )
        result["split_meta"]["train_size_used"] = len(optuna_indices)
        result["split_meta"]["used_subset_for_optuna"] = True

    return result
