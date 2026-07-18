from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import ModelConfig
from .data import CohortBundle, PipeSurvivalDataset, load_cohort, split_indices
from .metrics import bootstrap_intervals, evaluate_survival_predictions
from .model import DCTSTCN, survival_nll
from .utils import load_yaml, resolve_device, save_json, set_seed


def _make_model_config(config: dict[str, Any], cohort: CohortBundle) -> ModelConfig:
    return ModelConfig.from_dict(
        config["model"],
        dynamic_features=cohort.dynamic.shape[-1],
        static_features=cohort.static.shape[-1],
    )


def _loader(
    cohort: CohortBundle,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = PipeSurvivalDataset(
        cohort.dynamic,
        cohort.static,
        cohort.durations,
        cohort.events,
        indices,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _run_epoch(
    model: DCTSTCN,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip: float,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_count = 0
    for dynamic, static, durations, events, _ in loader:
        dynamic = dynamic.to(device)
        static = static.to(device)
        durations = durations.to(device)
        events = events.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        params = model(dynamic, static)
        loss = survival_nll(model, params, durations, events)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite survival loss encountered.")
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
        batch_size = int(durations.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_count += batch_size
    return total_loss / max(total_count, 1)


def train_dcts_tcn(
    cohort_dir: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
) -> Path:
    config = load_yaml(config_path)
    seed = int(config.get("seed", 2026))
    set_seed(seed)
    cohort = load_cohort(cohort_dir)
    indices = split_indices(cohort.metadata)
    training_config = config["training"]
    device = resolve_device(str(training_config.get("device", "auto")))
    model_config = _make_model_config(config, cohort)
    model = DCTSTCN(model_config).to(device)

    train_loader = _loader(
        cohort,
        indices["train"],
        int(training_config["batch_size"]),
        True,
        int(training_config.get("num_workers", 0)),
    )
    validation_loader = _loader(
        cohort,
        indices["validation"],
        int(training_config["batch_size"]),
        False,
        int(training_config.get("num_workers", 0)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "best_model.pt"
    best_validation = float("inf")
    patience_count = 0
    history: list[dict[str, float | int]] = []
    max_epochs = int(training_config["max_epochs"])
    patience = int(training_config["early_stopping_patience"])
    gradient_clip = float(training_config["gradient_clip"])

    for epoch in range(1, max_epochs + 1):
        train_loss = _run_epoch(model, train_loader, device, optimizer, gradient_clip)
        with torch.no_grad():
            validation_loss = _run_epoch(
                model, validation_loader, device, optimizer=None, gradient_clip=gradient_clip
            )
        history.append(
            {"epoch": epoch, "train_nll": train_loss, "validation_nll": validation_loss}
        )
        if validation_loss < best_validation - 1e-7:
            best_validation = validation_loss
            patience_count = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": asdict(model_config),
                    "project_config": config,
                    "dynamic_feature_names": cohort.dynamic_feature_names,
                    "static_feature_names": cohort.static_feature_names,
                    "best_validation_nll": best_validation,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    save_json(
        {
            "best_validation_nll": best_validation,
            "epochs_completed": len(history),
            "best_checkpoint": str(checkpoint_path),
            "device": str(device),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "receptive_field_quarters": model.receptive_field,
        },
        output / "training_summary.json",
    )
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[DCTSTCN, dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ModelConfig(**payload["model_config"])
    model = DCTSTCN(model_config).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def predict_dcts_tcn(
    model: DCTSTCN,
    cohort: CohortBundle,
    indices: np.ndarray,
    horizons: np.ndarray,
    rmst_horizon: float,
    rmst_step: float,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    loader = _loader(cohort, indices, batch_size, False, 0)
    survival_parts: list[np.ndarray] = []
    rmst_parts: list[np.ndarray] = []
    velocity_parts: list[np.ndarray] = []
    mixture_parts: list[np.ndarray] = []
    scale_parts: list[np.ndarray] = []
    shape_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    horizon_tensor = torch.as_tensor(horizons, dtype=torch.float32, device=device)
    with torch.inference_mode():
        for dynamic, static, _, _, original_indices in loader:
            dynamic = dynamic.to(device)
            static = static.to(device)
            params = model(dynamic, static)
            survival = model.survival_from_params(params, horizon_tensor)
            rmst = model.restricted_mean_from_params(params, rmst_horizon, rmst_step)
            survival_parts.append(survival.cpu().numpy())
            rmst_parts.append(rmst.cpu().numpy())
            velocity_parts.append(params.velocity.cpu().numpy())
            mixture_parts.append(params.mixture_weights.cpu().numpy())
            scale_parts.append(params.scales.cpu().numpy())
            shape_parts.append(
                params.shapes[None, :].expand(dynamic.shape[0], -1).cpu().numpy()
            )
            index_parts.append(original_indices.numpy())
    return {
        "indices": np.concatenate(index_parts),
        "survival": np.concatenate(survival_parts),
        "rmst": np.concatenate(rmst_parts),
        "velocity": np.concatenate(velocity_parts),
        "mixture_weights": np.concatenate(mixture_parts),
        "scales": np.concatenate(scale_parts),
        "shapes": np.concatenate(shape_parts),
    }


def evaluate_checkpoint(
    cohort_dir: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    bootstrap: bool = True,
) -> dict[str, Any]:
    cohort = load_cohort(cohort_dir)
    indices = split_indices(cohort.metadata)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    raw_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = raw_payload["project_config"]
    device = resolve_device(str(config["training"].get("device", "auto")))
    model, payload = load_checkpoint(checkpoint_path, device)
    evaluation_config = config["evaluation"]
    horizons = np.asarray(evaluation_config["horizons_years"], dtype=np.float32)
    predictions = predict_dcts_tcn(
        model,
        cohort,
        indices["test"],
        horizons,
        float(evaluation_config["rmst_horizon_years"]),
        float(evaluation_config["rmst_step_years"]),
        device,
    )

    test_idx = predictions["indices"]
    metrics, calibration = evaluate_survival_predictions(
        train_times=cohort.durations[indices["train"]],
        train_events=cohort.events[indices["train"]],
        test_times=cohort.durations[test_idx],
        test_events=cohort.events[test_idx],
        survival_matrix=predictions["survival"],
        horizons=horizons,
        predicted_rmst=predictions["rmst"],
        calibration_bins=int(evaluation_config["calibration_bins"]),
    )
    metrics["checkpoint_epoch"] = int(payload["epoch"])
    metrics["best_validation_nll"] = float(payload["best_validation_nll"])

    if bootstrap:
        metrics["bootstrap"] = bootstrap_intervals(
            train_times=cohort.durations[indices["train"]],
            train_events=cohort.events[indices["train"]],
            test_times=cohort.durations[test_idx],
            test_events=cohort.events[test_idx],
            survival_matrix=predictions["survival"],
            horizons=horizons,
            predicted_rmst=predictions["rmst"],
            repetitions=int(evaluation_config["bootstrap_repetitions"]),
            seed=int(config.get("seed", 2026)),
        )

    prediction_frame = cohort.metadata.loc[test_idx].reset_index(drop=True).copy()
    prediction_frame["predicted_rmst_years"] = predictions["rmst"]
    prediction_frame["degradation_velocity"] = predictions["velocity"]
    for horizon_index, horizon in enumerate(horizons):
        label = f"{float(horizon):g}y"
        prediction_frame[f"survival_{label}"] = predictions["survival"][:, horizon_index]
        prediction_frame[f"risk_{label}"] = 1.0 - predictions["survival"][:, horizon_index]
    for component in range(predictions["mixture_weights"].shape[1]):
        prediction_frame[f"mixture_weight_{component + 1}"] = predictions[
            "mixture_weights"
        ][:, component]
        prediction_frame[f"scale_{component + 1}"] = predictions["scales"][:, component]
        prediction_frame[f"shape_{component + 1}"] = predictions["shapes"][:, component]

    prediction_frame.to_csv(output / "test_predictions.csv", index=False)
    calibration.to_csv(output / "calibration.csv", index=False)
    save_json(metrics, output / "metrics.json")
    return metrics
