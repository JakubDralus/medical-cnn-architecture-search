"""Optuna study runner — creates/resumes a study and executes the search."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import optuna
from optuna.pruners import HyperbandPruner, MedianPruner
from optuna.samplers import TPESampler

from ..architecture.config import ArchitectureConfig
from .objective import OptunaObjective


def run_search(
    study_name: str,
    n_trials: int,
    storage_path: str,
    datasets: list[str],
    loaders: dict[str, Any],
    training_config: dict[str, Any],
    device,
) -> optuna.Study:
    """Create (or resume) an Optuna study and run the architecture search.

    Parameters
    ----------
    study_name : str
        Name for the Optuna study.
    n_trials : int
        Number of new trials to run.
    storage_path : str
        Path to SQLite database file (will be created if missing).
    datasets : list[str]
        Dataset names to evaluate each architecture on.
    loaders : dict
        Pre-built DataLoaders keyed by dataset name.
    training_config : dict
        Training hyperparameters.
    device : torch.device
        Device to train on.

    Returns
    -------
    optuna.Study
        The completed study object.
    """
    storage_url = f"sqlite:///{storage_path}"
    pruner_startup = training_config.get("pruner_startup_trials")

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        sampler=TPESampler(
            seed=42,
            n_startup_trials=5, 
            multivariate=True,
        ),
        pruner=MedianPruner(
            n_startup_trials=pruner_startup,
            n_warmup_steps=1,
        ),
        load_if_exists=True,
    )

    existing = len(study.trials)
    print(f"Study '{study_name}' created/loaded. Existing trials: {existing}")
    print(f"Starting {n_trials} new trials "
          f"({training_config.get('search_epochs')} epochs each)...")

    objective = OptunaObjective(datasets, loaders, training_config, device)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nSearch complete. Total trials: {len(study.trials)}")
    print(f"Best trial #{study.best_trial.number}: "
          f"mean_auc = {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    # --- Save best config ---
    results_dir = Path(storage_path).parent
    best_config = ArchitectureConfig(**study.best_params)
    best_config.to_json(results_dir / "best_config.json")

    # --- Save trials log CSV ---
    _save_trials_csv(study, datasets, results_dir / "trials_log.csv")

    return study


def _save_trials_csv(
    study: optuna.Study,
    datasets: list[str],
    csv_path: Path,
) -> None:
    """Write a human-readable CSV of all completed trials."""
    fieldnames = [
        "trial_id",
        "num_blocks",
        "base_channels",
        "channel_growth",
        "kernel_size",
        "block_type",
        "dropout_rate",
    ]
    for ds in datasets:
        fieldnames.append(f"auc_{ds}")
    fieldnames += ["mean_auc", "n_params", "duration_sec", "status"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for trial in study.trials:
            row = {"trial_id": trial.number, "status": trial.state.name}

            # Params
            for p in [
                "num_blocks", "base_channels", "channel_growth",
                "kernel_size", "block_type", "dropout_rate",
            ]:
                row[p] = trial.params.get(p, "")

            # Per-dataset AUC
            for ds in datasets:
                row[f"auc_{ds}"] = trial.user_attrs.get(f"auc_{ds}", "")

            row["mean_auc"] = trial.value if trial.value is not None else ""
            row["n_params"] = trial.user_attrs.get("n_params", "")
            row["duration_sec"] = trial.user_attrs.get("duration_sec", "")

            writer.writerow(row)

    print(f"Trials log saved to {csv_path}")
