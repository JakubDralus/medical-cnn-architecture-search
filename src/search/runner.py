"""Optuna study runner — creates/resumes a study and executes the search."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import optuna
from optuna.pruners import MedianPruner, PatientPruner
from optuna.samplers import TPESampler

from .metadata import (
    build_study_metadata,
    collect_dataset_metadata,
    resolve_study_dir,
    write_study_metadata,
)
from .objective import OptunaObjective
from .reporting import (
    build_trial_rows,
    export_best_trial,
    save_legacy_trials_csv,
    save_trials_summary_csv,
)


def _save_artifacts_and_finalize_metadata(
    *,
    study: optuna.Study,
    datasets: list[str],
    results_root: Path,
    study_dir: Path,
    study_name: str,
    run_id: str,
    metadata_path: Path,
    metadata: dict[str, Any],
) -> None:
    """Persist run artifacts and finalize study metadata."""
    # --- Save legacy and canonical trial artifacts ---
    trial_rows = build_trial_rows(study, datasets)

    # Keep legacy output path for notebook compatibility during migration.
    save_legacy_trials_csv(study, datasets, results_root / "trials_log.csv")
    save_legacy_trials_csv(study, datasets, study_dir / "trials_log.csv")

    canonical_csv_path = study_dir / "trials_summary.csv"
    save_trials_summary_csv(trial_rows, datasets, canonical_csv_path)

    export_best_trial(
        rows=trial_rows,
        datasets=datasets,
        best_path=study_dir / "best_trial.json",
        study_name=study_name,
        run_id=run_id,
    )

    metadata["status"] = "completed"
    metadata["finished_at_utc"] = datetime.now(UTC).isoformat()
    metadata["n_trials_total_after_run"] = len(study.trials)
    metadata["best_trial_number"] = study.best_trial.number
    metadata["best_value"] = float(study.best_value)
    metadata["artifacts"] = {
        "legacy_trials_csv": str((results_root / "trials_log.csv").as_posix()),
        "legacy_trials_csv_in_study_dir": str((study_dir / "trials_log.csv").as_posix()),
        "canonical_trials_csv": str(canonical_csv_path.as_posix()),
        "best_trial_json": str((study_dir / "best_trial.json").as_posix()),
    }
    write_study_metadata(metadata_path, metadata)
    print(f"Study artifacts directory: {study_dir}")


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
    results_root = Path(storage_path).parent
    study_dir, run_id = resolve_study_dir(results_root, study_name, training_config)

    started_at_utc = datetime.now(UTC).isoformat()
    metadata_path = study_dir / "study_metadata.json"
    dataset_metadata = collect_dataset_metadata(datasets, loaders)
    metadata = build_study_metadata(
        study_name=study_name,
        run_id=run_id,
        storage_path=storage_path,
        datasets=datasets,
        n_trials=n_trials,
        training_config=training_config,
        dataset_metadata=dataset_metadata,
        started_at_utc=started_at_utc,
    )
    write_study_metadata(metadata_path, metadata)

    # Search-space-aware defaults for the new stage-wise architecture params.
    # Keep these configurable from notebook/YAML via training_config.
    n_datasets = max(1, len(datasets))

    sampler_startup = training_config.get("sampler_startup_trials", 12)
    sampler_ei_candidates = training_config.get("sampler_ei_candidates", 48)

    pruner_startup = training_config.get("pruner_startup_trials", 12)
    pruner_warmup_epochs = training_config.get("pruner_warmup_epochs", 1)
    pruner_warmup_steps = max(1, int(pruner_warmup_epochs) * n_datasets)
    pruner = MedianPruner(
        n_startup_trials=pruner_startup,
        n_warmup_steps=pruner_warmup_steps,
        interval_steps=1,
    )
    patient_pruner = PatientPruner(pruner, patience=1)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        sampler=TPESampler(
            seed=42,
            n_startup_trials=sampler_startup,
            n_ei_candidates=sampler_ei_candidates,
            multivariate=True,
        ),
        pruner=patient_pruner,
        load_if_exists=True,
    )

    existing = len(study.trials)
    print(f"Study '{study_name}' created/loaded. Existing trials: {existing}")
    print(f"Starting {n_trials} new trials")
    print(
        "Optuna settings: "
        f"sampler_startup={sampler_startup}, "
        f"sampler_ei_candidates={sampler_ei_candidates}, "
        f"pruner={type(pruner).__name__}, "
        f"pruner_startup={pruner_startup}, "
        f"pruner_warmup_steps={pruner_warmup_steps}"
    )

    objective = OptunaObjective(datasets, loaders, training_config, device)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nSearch complete. Total trials: {len(study.trials)}")
    print(f"Best trial #{study.best_trial.number}: "
          f"mean_auc = {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    _save_artifacts_and_finalize_metadata(
        study=study,
        datasets=datasets,
        results_root=results_root,
        study_dir=study_dir,
        study_name=study_name,
        run_id=run_id,
        metadata_path=metadata_path,
        metadata=metadata,
    )

    return study
