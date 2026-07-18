from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import load_cohort


def plot_cohort(cohort_dir: str | Path, output_dir: str | Path) -> Path:
    cohort = load_cohort(cohort_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = cohort.metadata.copy()

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    year_counts = metadata.groupby("origin_year").size()
    axes[0, 0].plot(year_counts.index, year_counts.values)
    axes[0, 0].set_title("Chronological prediction origins")
    axes[0, 0].set_xlabel("Year")
    axes[0, 0].set_ylabel("Number of origins")

    material_counts = metadata["material"].value_counts()
    axes[0, 1].barh(material_counts.index, material_counts.values)
    axes[0, 1].set_title("Pipe materials")
    axes[0, 1].set_xlabel("Prediction origins")

    observed = metadata.loc[metadata["event"].eq(1), "duration_years"]
    axes[1, 0].hist(observed, bins=30, density=True, alpha=0.7)
    axes[1, 0].axvline(observed.median(), linestyle="--")
    axes[1, 0].set_title("Observed inter-break times")
    axes[1, 0].set_xlabel("Years to next recorded break")
    axes[1, 0].set_ylabel("Density")

    event_rates = metadata.groupby("split")["event"].mean().reindex(
        ["train", "validation", "test"]
    )
    axes[1, 1].bar(event_rates.index, event_rates.values * 100.0)
    axes[1, 1].set_title("Event-rate drift")
    axes[1, 1].set_ylabel("Observed events (%)")

    fig.tight_layout()
    path = output / "cohort_overview.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_training(training_history_csv: str | Path, output_dir: str | Path) -> Path:
    history = pd.read_csv(training_history_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["epoch"], history["train_nll"], label="Training")
    ax.plot(history["epoch"], history["validation_nll"], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Negative log-likelihood")
    ax.set_title("Optimization history")
    ax.legend()
    fig.tight_layout()
    path = output / "training_history.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_calibration(calibration_csv: str | Path, output_dir: str | Path) -> Path:
    calibration = pd.read_csv(calibration_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Ideal")
    ax.plot(
        calibration["mean_predicted_risk"],
        calibration["observed_risk"],
        marker="o",
        label="DCTS-TCN",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed risk")
    ax.set_title("Calibration at the final evaluation horizon")
    ax.legend()
    fig.tight_layout()
    path = output / "calibration.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rul_scatter(predictions_csv: str | Path, output_dir: str | Path) -> Path:
    frame = pd.read_csv(predictions_csv)
    frame = frame[frame["event"].eq(1)].copy()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(frame["duration_years"], frame["predicted_rmst_years"], alpha=0.65)
    maximum = max(
        float(frame["duration_years"].max()), float(frame["predicted_rmst_years"].max())
    )
    ax.plot([0, maximum], [0, maximum], linestyle="--")
    ax.set_xlabel("Observed time to next break (years)")
    ax.set_ylabel("Predicted restricted-mean RUL (years)")
    ax.set_title("Remaining-life estimates for uncensored test events")
    fig.tight_layout()
    path = output / "rul_scatter.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_horizon_metrics(metrics_json: str | Path, output_dir: str | Path) -> Path:
    with Path(metrics_json).open("r", encoding="utf-8") as handle:
        metrics: dict[str, Any] = json.load(handle)
    horizons = np.asarray(metrics["horizons_years"], dtype=float)
    auc = np.asarray(metrics["time_dependent_auc"], dtype=float)
    brier = np.asarray(metrics["brier_score"], dtype=float)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    axes[0].plot(horizons, auc, marker="o")
    axes[0].set_xlabel("Prediction horizon (years)")
    axes[0].set_ylabel("Time-dependent AUC")
    axes[0].set_title("Discrimination")
    axes[1].plot(horizons, brier, marker="o")
    axes[1].set_xlabel("Prediction horizon (years)")
    axes[1].set_ylabel("IPCW Brier score")
    axes[1].set_title("Probability error")
    fig.tight_layout()
    path = output / "horizon_metrics.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_standard_figures(
    cohort_dir: str | Path,
    run_dir: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    run = Path(run_dir)
    paths = [plot_cohort(cohort_dir, output_dir)]
    if (run / "training_history.csv").exists():
        paths.append(plot_training(run / "training_history.csv", output_dir))
    if (run / "calibration.csv").exists():
        paths.append(plot_calibration(run / "calibration.csv", output_dir))
    if (run / "test_predictions.csv").exists():
        paths.append(plot_rul_scatter(run / "test_predictions.csv", output_dir))
    if (run / "metrics.json").exists():
        paths.append(plot_horizon_metrics(run / "metrics.json", output_dir))
    return paths
