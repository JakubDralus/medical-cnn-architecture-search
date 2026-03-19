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
from tqdm.auto import tqdm

from ..architecture.builder import build_custom_model
from ..data.registry import DATASET_REGISTRY
from ..architecture.config import ArchitectureConfig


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
            logits = model(images)

            labels_np = labels.cpu().numpy()
            if task_type == "multi-class":
                # MedMNIST multiclass labels are typically [B, 1] -> [B].
                if labels_np.ndim > 1:
                    labels_np = np.squeeze(labels_np, axis=-1)
            else:  # multi-label
                # Keep 2-D shape [B, C] for per-class ROC-AUC.
                if labels_np.ndim == 1:
                    labels_np = labels_np[:, np.newaxis]

            if task_type == "multi-class":
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            else:  # multi-label
                probs = torch.sigmoid(logits).cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels_np)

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


def sample_architecture(trial: optuna.Trial) -> ArchitectureConfig:
    """Sample an architecture configuration from the Optuna search space."""

    # number of blocks per stage
    stage_blocks = (
        trial.suggest_int("blocks_s0", 1, 3),
        trial.suggest_int("blocks_s1", 1, 3),
        trial.suggest_int("blocks_s2", 1, 3),
    )
    base_channels = trial.suggest_categorical("base_channels", [32, 48, 64])
    channel_growth = trial.suggest_categorical("channel_growth", [1.0, 1.5, 2.0])
    kernel_size = trial.suggest_categorical("kernel_size", [3, 5])
    block_type = trial.suggest_categorical("block_type", ["plain", "residual", "se", "cbam"])
    dropout_rate = trial.suggest_categorical("dropout_rate", [0.0, 0.1, 0.2])

    return ArchitectureConfig(
        stage_blocks=stage_blocks,
        base_channels=base_channels,
        channel_growth=channel_growth,
        kernel_size=kernel_size,
        block_type=block_type,
        dropout_rate=dropout_rate,
    )


class OptunaObjective:
    """Callable Optuna objective that evaluates a sampled CNN architecture.

    Parameters
    ----------
    datasets : list[str]
        Dataset names (keys in DATASET_REGISTRY) to evaluate on.
    loaders : dict[str, Any]
        Pre-built DataLoaders: ``{ds_name: {"train": ..., "val": ..., "spec": ...}}``.
    training_config : dict[str, Any]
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

    def __call__(self, trial: optuna.Trial) -> float:
        t_start = time.time()

        # 1. Sample architecture
        config: ArchitectureConfig = sample_architecture(trial)

        # 2. Per-trial seed
        base_seed = self.training_config.get("base_seed", 42)
        _set_seed(base_seed + trial.number)

        search_epochs = self.training_config.get("search_epochs")
        lr = self.training_config.get("learning_rate")
        weight_decay = self.training_config.get("weight_decay")

        auc_scores = []

        ds_bar = tqdm(enumerate(self.datasets), total=len(self.datasets), 
                      desc=f"Trial {trial.number}", unit="ds", leave=False)
        for ds_idx, ds_name in ds_bar:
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
            use_weights = self.training_config.get("use_loss_weights", self.training_config.get("loss_weights"))
            weight_tensor = None
            if use_weights and self.loaders[ds_name].get("loss_weights") is not None:
                weight_tensor = self.loaders[ds_name]["loss_weights"].to(self.device)

            if spec.loss_type == "cross_entropy":
                loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
            else:
                loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)

            optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=search_epochs
            )

            # 5. Train loop
            epoch_auc = 0.5
            epoch_bar = tqdm(range(search_epochs), desc=f"{ds_name} epochs", unit="ep", leave=False)
            for epoch in epoch_bar:
                model.train()
                for images, labels in train_loader:
                    images = images.to(self.device)

                    if spec.loss_type == "cross_entropy":
                        # MedMNIST multiclass labels come as [B, 1]; CE expects [B] long.
                        labels = labels.squeeze(-1).long().to(self.device)
                    else:
                        # BCEWithLogitsLoss expects floating targets matching logits shape.
                        labels = labels.float().to(self.device)

                    optimizer.zero_grad()
                    logits = model(images)
                    loss = loss_fn(logits, labels)
                    loss.backward()
                    optimizer.step()

                scheduler.step()

                # Prune inside epoch: evaluate and report after each epoch
                epoch_auc = _compute_macro_auc(model, val_loader, spec.task_type, self.device)
                global_step = ds_idx * search_epochs + epoch
                trial.report(epoch_auc, step=global_step)
                epoch_bar.set_postfix(epoch=epoch + 1, auc=f"{epoch_auc:.4f}")
                
                if trial.should_prune():
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    trial.set_user_attr(f"auc_{ds_name}", epoch_auc)
                    trial.set_user_attr("duration_sec", round(time.time() - t_start, 1))
                    raise optuna.TrialPruned()

            # 6. Use final epoch AUC (already computed above)
            auc = epoch_auc
            auc_scores.append(auc)
            ds_bar.set_postfix(auc=f"{auc:.4f}")

            # Store per-dataset AUC
            trial.set_user_attr(f"auc_{ds_name}", auc)

            # Clean up GPU memory
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mean_auc = float(np.mean(auc_scores))
        trial.set_user_attr("duration_sec", round(time.time() - t_start, 1))

        return mean_auc
