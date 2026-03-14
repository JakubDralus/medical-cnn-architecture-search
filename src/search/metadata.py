"""Metadata helpers for Optuna study runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_run_id() -> str:
    """Create a deterministic UTC run identifier."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def resolve_study_dir(
    results_root: Path,
    study_name: str,
    training_config: dict[str, Any],
) -> tuple[Path, str]:
    """Resolve and create the per-study artifact directory."""
    run_id = str(training_config.get("run_id") or utc_run_id())
    study_dir = results_root / "studies" / f"{study_name}__{run_id}"
    study_dir.mkdir(parents=True, exist_ok=True)
    return study_dir, run_id


def write_study_metadata(metadata_path: Path, payload: dict[str, Any]) -> None:
    """Persist study metadata as JSON."""
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def build_study_metadata(
    study_name: str,
    run_id: str,
    storage_path: str,
    datasets: list[str],
    n_trials: int,
    training_config: dict[str, Any],
    dataset_metadata: dict[str, Any],
    started_at_utc: str,
) -> dict[str, Any]:
    """Create the run-level metadata payload."""
    return {
        "study_name": study_name,
        "run_id": run_id,
        "status": "running",
        "started_at_utc": started_at_utc,
        "finished_at_utc": None,
        "storage_path": storage_path,
        "datasets": datasets,
        "n_trials_requested": n_trials,
        "dataset_metadata": dataset_metadata,
        "search_config": {
            "search_epochs": training_config.get("search_epochs"),
            "batch_size": training_config.get("batch_size"),
            "image_size": training_config.get("image_size"),
            "optuna_train_fraction": training_config.get("optuna_train_fraction"),
        },
        "optimizer_config": {
            "optimizer": training_config.get("optimizer"),
            "learning_rate": training_config.get("learning_rate"),
            "weight_decay": training_config.get("weight_decay"),
            "scheduler": training_config.get("scheduler"),
        },
        "optuna_config": {
            "sampler": "TPESampler",
            "sampler_seed": 42,
            "sampler_startup_trials": training_config.get("sampler_startup_trials", 10),
            "sampler_ei_candidates": training_config.get("sampler_ei_candidates", 48),
            "pruner": "MedianPruner",
            "pruner_startup_trials": training_config.get("pruner_startup_trials", 10),
            "pruner_warmup_epochs": training_config.get("pruner_warmup_epochs", 2),
        },
    }


def collect_dataset_metadata(
    datasets: list[str],
    loaders: dict[str, Any],
) -> dict[str, Any]:
    """Collect split metadata from loader outputs for all datasets."""
    metadata: dict[str, Any] = {}
    for ds in datasets:
        loader_bundle = loaders.get(ds, {})
        split_meta = loader_bundle.get("split_meta", {})

        if split_meta:
            metadata[ds] = split_meta
            continue

        train_loader = loader_bundle.get("train")
        val_loader = loader_bundle.get("val")
        test_loader = loader_bundle.get("test")
        metadata[ds] = {
            "dataset": ds,
            "train_size_total": len(train_loader.dataset) if train_loader is not None else None,
            "train_size_used": len(train_loader.dataset) if train_loader is not None else None,
            "val_size": len(val_loader.dataset) if val_loader is not None else None,
            "test_size": len(test_loader.dataset) if test_loader is not None else None,
            "optuna_train_fraction": None,
            "split_seed": None,
            "stratified": None,
            "used_subset_for_optuna": None,
        }
    return metadata
