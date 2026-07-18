from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import ModelConfig
from .data import CohortBundle, PipeSurvivalDataset, load_cohort, split_indices
from .metrics import KaplanMeier, evaluate_survival_predictions
from .model import TemporalEncoder
from .utils import load_yaml, resolve_device, save_json, set_seed


def temporal_summary_features(cohort: CohortBundle) -> np.ndarray:
    dynamic = cohort.dynamic.astype(np.float64)
    summaries = np.concatenate(
        [dynamic.sum(axis=1), dynamic.mean(axis=1), dynamic[:, -1, :]], axis=1
    )
    return np.concatenate([cohort.static.astype(np.float64), summaries], axis=1)


def _standardize_train(
    features: np.ndarray, train_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features[train_indices].mean(axis=0)
    std = features[train_indices].std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (features - mean) / std, mean, std


class DiscreteHazardNetwork(nn.Module):
    def __init__(
        self,
        kind: Literal["mlp", "lstm", "tcn"],
        dynamic_features: int,
        static_features: int,
        history_length: int,
        hidden_dim: int,
        time_bins: int,
        dropout: float,
        tcn_model_config: dict[str, Any],
    ) -> None:
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(history_length * dynamic_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            encoded_size = hidden_dim
        elif kind == "lstm":
            self.encoder = nn.LSTM(
                input_size=dynamic_features,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            encoded_size = hidden_dim
        elif kind == "tcn":
            config = ModelConfig.from_dict(
                tcn_model_config,
                dynamic_features=dynamic_features,
                static_features=static_features,
            )
            self.encoder = TemporalEncoder(config)
            encoded_size = config.temporal_channels
        else:
            raise ValueError(f"Unknown discrete-hazard model kind: {kind}")
        self.head = nn.Sequential(
            nn.Linear(encoded_size + static_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, time_bins),
        )

    def forward(self, dynamic: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        if self.kind == "lstm":
            _, (hidden, _) = self.encoder(dynamic)
            encoded = hidden[-1]
        else:
            encoded = self.encoder(dynamic)
        return self.head(torch.cat([encoded, static], dim=-1))


def discrete_hazard_nll(
    logits: torch.Tensor,
    durations: torch.Tensor,
    events: torch.Tensor,
    bin_width: float,
) -> torch.Tensor:
    bins = logits.shape[1]
    raw_index = torch.floor(durations / bin_width).long()
    event_in_range = (events > 0.5) & (raw_index < bins)
    event_index = torch.clamp(raw_index, 0, bins - 1)
    time_axis = torch.arange(bins, device=logits.device)[None, :]
    survived_bins = time_axis < raw_index[:, None]
    log_hazard = F.logsigmoid(logits)
    log_survival = F.logsigmoid(-logits)
    likelihood = (log_survival * survived_bins).sum(dim=1)
    event_term = log_hazard.gather(1, event_index[:, None]).squeeze(1)
    likelihood = likelihood + event_in_range.to(logits.dtype) * event_term
    return -likelihood.mean()


def _train_discrete_model(
    kind: Literal["mlp", "lstm", "tcn"],
    cohort: CohortBundle,
    config: dict[str, Any],
    device: torch.device,
) -> DiscreteHazardNetwork:
    splits = split_indices(cohort.metadata)
    neural = config["neural_baselines"]
    training = config["training"]
    model = DiscreteHazardNetwork(
        kind=kind,
        dynamic_features=cohort.dynamic.shape[-1],
        static_features=cohort.static.shape[-1],
        history_length=cohort.dynamic.shape[1],
        hidden_dim=int(neural["hidden_dim"]),
        time_bins=int(neural["time_bins"]),
        dropout=float(neural["dropout"]),
        tcn_model_config=config["model"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    train_loader = DataLoader(
        PipeSurvivalDataset(
            cohort.dynamic, cohort.static, cohort.durations, cohort.events, splits["train"]
        ),
        batch_size=int(training["batch_size"]),
        shuffle=True,
    )
    validation_loader = DataLoader(
        PipeSurvivalDataset(
            cohort.dynamic,
            cohort.static,
            cohort.durations,
            cohort.events,
            splits["validation"],
        ),
        batch_size=int(training["batch_size"]),
        shuffle=False,
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    patience_count = 0
    patience = int(neural["early_stopping_patience"])
    for _ in range(int(neural["max_epochs"])):
        model.train()
        for dynamic, static, durations, events, _ in train_loader:
            dynamic, static = dynamic.to(device), static.to(device)
            durations, events = durations.to(device), events.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(dynamic, static)
            loss = discrete_hazard_nll(
                logits, durations, events, float(neural["bin_width_years"])
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
            optimizer.step()
        model.eval()
        total, count = 0.0, 0
        with torch.inference_mode():
            for dynamic, static, durations, events, _ in validation_loader:
                dynamic, static = dynamic.to(device), static.to(device)
                durations, events = durations.to(device), events.to(device)
                loss = discrete_hazard_nll(
                    model(dynamic, static),
                    durations,
                    events,
                    float(neural["bin_width_years"]),
                )
                total += float(loss.cpu()) * len(durations)
                count += len(durations)
        validation_loss = total / max(count, 1)
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            patience_count = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            patience_count += 1
            if patience_count >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"Training failed for {kind} baseline.")
    model.load_state_dict(best_state)
    return model


def _predict_discrete(
    model: DiscreteHazardNetwork,
    cohort: CohortBundle,
    indices: np.ndarray,
    horizons: np.ndarray,
    bin_width: float,
    rmst_horizon: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        PipeSurvivalDataset(
            cohort.dynamic, cohort.static, cohort.durations, cohort.events, indices
        ),
        batch_size=256,
        shuffle=False,
    )
    all_survival_bins: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for dynamic, static, _, _, _ in loader:
            logits = model(dynamic.to(device), static.to(device))
            hazards = torch.sigmoid(logits)
            survival_bins = torch.cumprod(1.0 - hazards, dim=1)
            all_survival_bins.append(survival_bins.cpu().numpy())
    survival_bins = np.concatenate(all_survival_bins)
    horizon_survival = np.ones((len(indices), len(horizons)), dtype=float)
    for column, horizon in enumerate(horizons):
        completed_bins = int(np.floor(float(horizon) / bin_width + 1e-9))
        if completed_bins > 0:
            horizon_survival[:, column] = survival_bins[
                :, min(completed_bins - 1, survival_bins.shape[1] - 1)
            ]
    rmst_bins = min(int(np.floor(rmst_horizon / bin_width)), survival_bins.shape[1])
    if rmst_bins == 0:
        rmst = np.zeros(len(indices), dtype=float)
    else:
        survival_at_starts = np.concatenate(
            [np.ones((len(indices), 1)), survival_bins[:, : rmst_bins - 1]], axis=1
        )
        rmst = survival_at_starts.sum(axis=1) * bin_width
    return horizon_survival, rmst


@dataclass
class WeibullAFT:
    beta: np.ndarray
    shape: float

    def predict(self, features: np.ndarray, horizons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        log_scale = np.clip(features @ self.beta, -5.0, 6.0)
        scale = np.exp(log_scale)
        survival = np.exp(-((horizons[None, :] / scale[:, None]) ** self.shape))
        grid = np.arange(0.0, 30.0 + 0.25, 0.25)
        grid_survival = np.exp(-((grid[None, :] / scale[:, None]) ** self.shape))
        rmst = np.trapezoid(grid_survival, grid, axis=1)
        return survival, rmst


def fit_weibull_aft(
    features: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
) -> WeibullAFT:
    torch.manual_seed(seed)
    x = torch.as_tensor(features, dtype=torch.float32)
    t = torch.as_tensor(times, dtype=torch.float32).clamp_min(1e-6)
    e = torch.as_tensor(events, dtype=torch.float32)
    beta = nn.Parameter(torch.zeros(features.shape[1]))
    raw_shape = nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.Adam([beta, raw_shape], lr=0.02, weight_decay=1e-4)
    best = float("inf")
    best_values: tuple[np.ndarray, float] | None = None
    patience = 30
    stale = 0

    def loss_for(index_array: np.ndarray) -> torch.Tensor:
        idx = torch.as_tensor(index_array, dtype=torch.long)
        log_scale = torch.clamp(x[idx] @ beta, -5.0, 6.0)
        shape = F.softplus(raw_shape) + 0.25
        log_t = torch.log(t[idx])
        log_ratio = log_t - log_scale
        power = torch.exp(torch.clamp(shape * log_ratio, max=30.0))
        log_survival = -power
        log_density = torch.log(shape) - log_scale + (shape - 1.0) * log_ratio - power
        return -(e[idx] * log_density + (1.0 - e[idx]) * log_survival).mean()

    for _ in range(500):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(train_indices)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            validation = float(loss_for(validation_indices))
        if validation < best - 1e-7:
            best = validation
            stale = 0
            best_values = (
                beta.detach().cpu().numpy().copy(),
                float((F.softplus(raw_shape) + 0.25).detach()),
            )
        else:
            stale += 1
            if stale >= patience:
                break
    if best_values is None:
        raise RuntimeError("Weibull-AFT optimization failed.")
    return WeibullAFT(beta=best_values[0], shape=best_values[1])


@dataclass
class CoxPH:
    beta: np.ndarray
    baseline_times: np.ndarray
    baseline_cumulative_hazard: np.ndarray

    def predict(self, features: np.ndarray, horizons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        relative_risk = np.exp(np.clip(features @ self.beta, -20.0, 20.0))
        h0 = _step_values(self.baseline_times, self.baseline_cumulative_hazard, horizons)
        survival = np.exp(-relative_risk[:, None] * h0[None, :])
        grid = np.arange(0.0, 30.0 + 0.25, 0.25)
        h0_grid = _step_values(self.baseline_times, self.baseline_cumulative_hazard, grid)
        grid_survival = np.exp(-relative_risk[:, None] * h0_grid[None, :])
        rmst = np.trapezoid(grid_survival, grid, axis=1)
        return survival, rmst


def _step_values(times: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(times, query, side="right") - 1
    result = np.zeros_like(query, dtype=float)
    valid = indices >= 0
    result[valid] = values[indices[valid]]
    return result


def fit_cox_ph(
    features: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
) -> CoxPH:
    torch.manual_seed(seed)
    x = torch.as_tensor(features, dtype=torch.float32)
    t = torch.as_tensor(times, dtype=torch.float32)
    e = torch.as_tensor(events, dtype=torch.float32)
    beta = nn.Parameter(torch.zeros(features.shape[1]))
    optimizer = torch.optim.Adam([beta], lr=0.02, weight_decay=1e-4)

    def partial_loss(index_array: np.ndarray) -> torch.Tensor:
        idx = torch.as_tensor(index_array, dtype=torch.long)
        local_x, local_t, local_e = x[idx], t[idx], e[idx]
        eta = local_x @ beta
        order = torch.argsort(local_t, descending=True)
        eta_ordered = eta[order]
        event_ordered = local_e[order]
        log_risk = torch.logcumsumexp(eta_ordered, dim=0)
        event_count = event_ordered.sum().clamp_min(1.0)
        return -((eta_ordered - log_risk) * event_ordered).sum() / event_count

    best = float("inf")
    best_beta: np.ndarray | None = None
    stale = 0
    for _ in range(400):
        optimizer.zero_grad(set_to_none=True)
        loss = partial_loss(train_indices)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            validation = float(partial_loss(validation_indices))
        if validation < best - 1e-7:
            best = validation
            stale = 0
            best_beta = beta.detach().cpu().numpy().copy()
        else:
            stale += 1
            if stale >= 30:
                break
    if best_beta is None:
        raise RuntimeError("Cox-PH optimization failed.")

    eta = features[train_indices] @ best_beta
    train_times = times[train_indices]
    train_events = events[train_indices].astype(int)
    unique_event_times = np.unique(train_times[train_events == 1])
    increments: list[float] = []
    cumulative = 0.0
    cumulative_values: list[float] = []
    exp_eta = np.exp(np.clip(eta, -20.0, 20.0))
    for event_time in unique_event_times:
        d = np.sum((train_times == event_time) & (train_events == 1))
        risk_sum = np.sum(exp_eta[train_times >= event_time])
        increment = d / max(risk_sum, 1e-12)
        increments.append(increment)
        cumulative += increment
        cumulative_values.append(cumulative)
    return CoxPH(
        beta=best_beta,
        baseline_times=unique_event_times,
        baseline_cumulative_hazard=np.asarray(cumulative_values),
    )


def fit_xgboost_aft(
    features: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
) -> Any:
    import xgboost as xgb

    def matrix(indices: np.ndarray) -> xgb.DMatrix:
        data = xgb.DMatrix(features[indices])
        lower = times[indices]
        upper = np.where(events[indices] > 0.5, times[indices], np.inf)
        data.set_float_info("label_lower_bound", lower)
        data.set_float_info("label_upper_bound", upper)
        return data

    train_matrix = matrix(train_indices)
    validation_matrix = matrix(validation_indices)
    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "tree_method": "hist",
        "max_depth": 3,
        "eta": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "seed": seed,
    }
    return xgb.train(
        params,
        train_matrix,
        num_boost_round=500,
        evals=[(validation_matrix, "validation")],
        early_stopping_rounds=30,
        verbose_eval=False,
    )


def predict_xgboost_aft(
    model: Any, features: np.ndarray, horizons: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    import xgboost as xgb

    location = model.predict(xgb.DMatrix(features))
    scale = 1.0
    safe_horizons = np.clip(horizons, 1e-8, None)
    z = (np.log(safe_horizons)[None, :] - location[:, None]) / scale
    survival = 1.0 - ndtr(z)
    grid = np.arange(0.0, 30.0 + 0.25, 0.25)
    safe_grid = np.clip(grid, 1e-8, None)
    grid_survival = 1.0 - ndtr((np.log(safe_grid)[None, :] - location[:, None]) / scale)
    grid_survival[:, 0] = 1.0
    rmst = np.trapezoid(grid_survival, grid, axis=1)
    return survival, rmst


def run_baselines(
    cohort_dir: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    include_xgboost: bool = True,
) -> dict[str, Any]:
    config = load_yaml(config_path)
    seed = int(config.get("seed", 2026))
    set_seed(seed)
    cohort = load_cohort(cohort_dir)
    splits = split_indices(cohort.metadata)
    horizons = np.asarray(config["evaluation"]["horizons_years"], dtype=float)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(str(config["training"].get("device", "auto")))

    features, mean, std = _standardize_train(temporal_summary_features(cohort), splits["train"])
    train_times = cohort.durations[splits["train"]]
    train_events = cohort.events[splits["train"]]
    test_times = cohort.durations[splits["test"]]
    test_events = cohort.events[splits["test"]]
    results: dict[str, Any] = {}
    prediction_frames: list[pd.DataFrame] = []

    def record(name: str, survival: np.ndarray, rmst: np.ndarray) -> None:
        metrics, calibration = evaluate_survival_predictions(
            train_times,
            train_events,
            test_times,
            test_events,
            survival,
            horizons,
            rmst,
            int(config["evaluation"]["calibration_bins"]),
        )
        results[name] = metrics
        calibration.to_csv(output / f"calibration_{name}.csv", index=False)
        frame = cohort.metadata.loc[splits["test"]].reset_index(drop=True).copy()
        frame.insert(0, "model", name)
        frame["predicted_rmst_years"] = rmst
        for index, horizon in enumerate(horizons):
            frame[f"survival_{horizon:g}y"] = survival[:, index]
            frame[f"risk_{horizon:g}y"] = 1.0 - survival[:, index]
        prediction_frames.append(frame)

    # Kaplan-Meier baseline.
    km = KaplanMeier.fit(train_times, train_events.astype(int))
    km_survival_vector = km.predict(horizons)
    km_survival = np.repeat(km_survival_vector[None, :], len(test_times), axis=0)
    grid = np.arange(0.0, 30.0 + 0.25, 0.25)
    km_rmst_value = float(np.trapezoid(km.predict(grid), grid))
    record("kaplan_meier", km_survival, np.full(len(test_times), km_rmst_value))

    weibull = fit_weibull_aft(
        features,
        cohort.durations,
        cohort.events,
        splits["train"],
        splits["validation"],
        seed,
    )
    record("weibull_aft", *weibull.predict(features[splits["test"]], horizons))

    cox = fit_cox_ph(
        features,
        cohort.durations,
        cohort.events,
        splits["train"],
        splits["validation"],
        seed,
    )
    record("cox_ph", *cox.predict(features[splits["test"]], horizons))

    if include_xgboost:
        xgb_model = fit_xgboost_aft(
            features,
            cohort.durations,
            cohort.events,
            splits["train"],
            splits["validation"],
            seed,
        )
        record(
            "xgboost_aft",
            *predict_xgboost_aft(xgb_model, features[splits["test"]], horizons),
        )

    for kind in ("mlp", "lstm", "tcn"):
        model = _train_discrete_model(kind, cohort, config, device)
        survival, rmst = _predict_discrete(
            model,
            cohort,
            splits["test"],
            horizons,
            float(config["neural_baselines"]["bin_width_years"]),
            float(config["evaluation"]["rmst_horizon_years"]),
            device,
        )
        record(f"{kind}_surv", survival, rmst)

    save_json(results, output / "baseline_metrics.json")
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        output / "baseline_predictions.csv", index=False
    )
    save_json(
        {"feature_mean": mean.tolist(), "feature_std": std.tolist()},
        output / "baseline_feature_scaler.json",
    )
    return results
