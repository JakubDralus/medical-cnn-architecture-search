"""Reporting helpers for Optuna study artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import optuna


def build_trial_rows(study: optuna.Study, datasets: list[str]) -> list[dict[str, Any]]:
    """Build canonical per-trial rows for export."""
    rows: list[dict[str, Any]] = []

    for trial in study.trials:
        row: dict[str, Any] = {
            "trial_id": trial.number,
            "status": trial.state.name,
            "is_pruned": trial.state.name == "PRUNED",
            "blocks_s0": trial.params.get("blocks_s0", ""),
            "blocks_s1": trial.params.get("blocks_s1", ""),
            "blocks_s2": trial.params.get("blocks_s2", ""),
            "base_channels": trial.params.get("base_channels", ""),
            "channel_growth": trial.params.get("channel_growth", ""),
            "kernel_size": trial.params.get("kernel_size", ""),
            "block_type": trial.params.get("block_type", ""),
            "dropout_rate": trial.params.get("dropout_rate", ""),
            "mean_auc": trial.value if trial.value is not None else "",
            "n_params": trial.user_attrs.get("n_params", ""),
            "duration_sec": trial.user_attrs.get("duration_sec", ""),
        }

        for ds in datasets:
            row[f"auc_{ds}"] = trial.user_attrs.get(f"auc_{ds}", "")

        rows.append(row)

    complete_rows = [r for r in rows if r["status"] == "COMPLETE" and r["mean_auc"] != ""]
    complete_rows.sort(key=lambda r: r["mean_auc"], reverse=True)
    rank_map = {r["trial_id"]: idx + 1 for idx, r in enumerate(complete_rows)}

    for row in rows:
        row["rank"] = rank_map.get(row["trial_id"], "")

    return rows


def _canonical_fieldnames(datasets: list[str]) -> list[str]:
    """Field order for canonical CSV exports."""
    fieldnames = [
        "trial_id",
        "status",
        "is_pruned",
        "rank",
        "blocks_s0",
        "blocks_s1",
        "blocks_s2",
        "base_channels",
        "channel_growth",
        "kernel_size",
        "block_type",
        "dropout_rate",
    ]
    for ds in datasets:
        fieldnames.append(f"auc_{ds}")
    fieldnames += ["mean_auc", "n_params", "duration_sec"]
    return fieldnames


def save_trials_summary_csv(
    rows: list[dict[str, Any]],
    datasets: list[str],
    csv_path: Path,
) -> None:
    """Write canonical trials summary CSV."""
    fieldnames = _canonical_fieldnames(datasets)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def export_best_trial(
    rows: list[dict[str, Any]],
    datasets: list[str],
    best_path: Path,
    study_name: str,
    run_id: str,
) -> None:
    """Export best-trial JSON artifact from canonical rows."""
    complete_rows = [r for r in rows if r["status"] == "COMPLETE" and r["rank"] != ""]
    complete_rows.sort(key=lambda r: r["rank"])

    best_trial_payload: dict[str, Any] | None = None
    if complete_rows:
        row = complete_rows[0]
        params = {
            "blocks_s0": row["blocks_s0"],
            "blocks_s1": row["blocks_s1"],
            "blocks_s2": row["blocks_s2"],
            "base_channels": row["base_channels"],
            "channel_growth": row["channel_growth"],
            "kernel_size": row["kernel_size"],
            "block_type": row["block_type"],
            "dropout_rate": row["dropout_rate"],
        }
        auc_by_dataset = {ds: row.get(f"auc_{ds}", "") for ds in datasets}
        best_trial_payload = {
            "rank": row["rank"],
            "trial_id": row["trial_id"],
            "status": row["status"],
            "mean_auc": row["mean_auc"],
            "n_params": row["n_params"],
            "duration_sec": row["duration_sec"],
            "params": params,
            "auc_by_dataset": auc_by_dataset,
        }

    best_payload: dict[str, Any] = {
        "study_name": study_name,
        "run_id": run_id,
        "best_trial": best_trial_payload,
    }

    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2)


def save_legacy_trials_csv(
    study: optuna.Study,
    datasets: list[str],
    csv_path: Path,
) -> None:
    """Write legacy CSV kept for notebook compatibility."""
    fieldnames = [
        "trial_id",
        "stage_blocks",
        "base_channels",
        "channel_growth",
        "kernel_size",
        "block_type",
        "dropout_rate",
    ]
    for ds in datasets:
        fieldnames.append(f"auc_{ds}")
    fieldnames += ["mean_auc", "n_params", "duration_sec", "status"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for trial in study.trials:
            row = {"trial_id": trial.number, "status": trial.state.name}

            # Assemble stage_blocks tuple from individual params.
            stage_blocks = (
                trial.params.get("blocks_s0", ""),
                trial.params.get("blocks_s1", ""),
                trial.params.get("blocks_s2", ""),
                # trial.params.get("blocks_s3", ""),
            )
            row["stage_blocks"] = str(stage_blocks)

            for p in [
                "base_channels", "channel_growth", "kernel_size", "block_type", "dropout_rate"
            ]:
                row[p] = trial.params.get(p, "")

            for ds in datasets:
                row[f"auc_{ds}"] = trial.user_attrs.get(f"auc_{ds}", "")

            row["mean_auc"] = trial.value if trial.value is not None else ""
            row["n_params"] = trial.user_attrs.get("n_params", "")
            row["duration_sec"] = trial.user_attrs.get("duration_sec", "")

            writer.writerow(row)

    print(f"Trials log saved to {csv_path}")
