"""Optuna objective — trains a sampled architecture on all datasets and returns mean macro-AUC."""

from __future__ import annotations

import random
import time
from typing import Any
                
import optuna
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from ..architecture.builder import build_custom_model
from ..data.registry import DATASET_REGISTRY
from .sampler import sample_architecture


def _set_seed(seed: int) -> None:
    """Set global random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _compute_macro_auc(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    task_type: str,
    device: torch.device,
) -> float:
    """Compute macro-AUC on a validation loader.

    Returns 0.5 as fallback if AUC cannot be computed (e.g. single-class predictions).
    """
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.squeeze()
            logits = model(images)

            if task_type == "multi-class":
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            else:  # multi-label
                probs = torch.sigmoid(logits).cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    try:
        if task_type == "multi-class":
            auc = roc_auc_score(
                all_labels, all_probs, multi_class="ovr", average="macro"
            )
        else:  # multi-label
            auc = roc_auc_score(all_labels, all_probs, average="macro")
    except ValueError:
        auc = 0.5

    return float(auc)


def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class OptunaObjective:
    """Callable Optuna objective that evaluates a sampled CNN architecture.

    Parameters
    ----------
    datasets : list[str]
        Dataset names (keys in DATASET_REGISTRY) to evaluate on.
    loaders : dict
        Pre-built DataLoaders: ``{ds_name: {"train": ..., "val": ..., "spec": ...}}``.
    training_config : dict
        Training hyperparameters (learning_rate, search_epochs, etc.).
    device : torch.device
        Device to train on.
    """

    def __init__(
        self,
        datasets: list[str],
        loaders: dict[str, Any],
        training_config: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.datasets = datasets
        self.loaders = loaders
        self.training_config = training_config
        self.device = device

    def __call__(self, trial) -> float:
        t_start = time.time()

        # 1. Sample architecture
        config = sample_architecture(trial)

        # 2. Per-trial seed
        base_seed = self.training_config.get("base_seed", 42)
        _set_seed(base_seed + trial.number)

        search_epochs = self.training_config.get("search_epochs")
        lr = self.training_config.get("learning_rate")
        weight_decay = self.training_config.get("weight_decay")

        auc_scores = []

        for ds_idx, ds_name in enumerate(self.datasets):
            spec = DATASET_REGISTRY[ds_name]
            train_loader = self.loaders[ds_name]["train"]
            val_loader = self.loaders[ds_name]["val"]

            # 3. Build model
            model = build_custom_model(
                config, in_channels=3, num_classes=spec.num_classes
            )
            model = model.to(self.device)
            n_params = _count_parameters(model)

            # Store param count as trial attribute (once)
            if ds_idx == 0:
                trial.set_user_attr("n_params", n_params)
                trial.set_user_attr("config", config.to_dict())

            # 4. Loss / optimizer / scheduler
            if spec.loss_type == "cross_entropy":
                loss_fn = nn.CrossEntropyLoss()
            else:
                loss_fn = nn.BCEWithLogitsLoss()

            optimizer = torch.optim.Adam(
                model.parameters(), lr=lr, weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=search_epochs
            )

            # 5. Train loop
            for epoch in range(search_epochs):
                model.train()
                for images, labels in train_loader:
                    images = images.to(self.device)
                    labels = labels.squeeze().long().to(self.device)

                    optimizer.zero_grad()
                    logits = model(images)
                    loss = loss_fn(logits, labels)
                    loss.backward()
                    optimizer.step()

                scheduler.step()

            # 6. Evaluate
            auc = _compute_macro_auc(model, val_loader, spec.task_type, self.device)
            auc_scores.append(auc)

            # Store per-dataset AUC
            trial.set_user_attr(f"auc_{ds_name}", auc)

            # Report intermediate value for pruning
            trial.report(np.mean(auc_scores), step=ds_idx)
            if trial.should_prune():
                # Clean up before raising
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise optuna.TrialPruned()

            # Clean up GPU memory
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mean_auc = float(np.mean(auc_scores))
        trial.set_user_attr("duration_sec", round(time.time() - t_start, 1))

        return mean_auc
