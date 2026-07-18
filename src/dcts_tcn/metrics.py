from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class KaplanMeier:
    event_times: np.ndarray
    survival_after: np.ndarray

    @classmethod
    def fit(cls, times: np.ndarray, events: np.ndarray) -> "KaplanMeier":
        times = np.asarray(times, dtype=float)
        events = np.asarray(events, dtype=int)
        order = np.argsort(times)
        times = times[order]
        events = events[order]
        unique_times = np.unique(times[events == 1])
        survival_values: list[float] = []
        survival = 1.0
        for time in unique_times:
            at_risk = np.sum(times >= time)
            observed = np.sum((times == time) & (events == 1))
            if at_risk > 0:
                survival *= 1.0 - observed / at_risk
            survival_values.append(survival)
        return cls(
            event_times=np.asarray(unique_times, dtype=float),
            survival_after=np.asarray(survival_values, dtype=float),
        )

    def predict(
        self, values: np.ndarray | float, left_limit: bool = False
    ) -> np.ndarray | float:
        query = np.asarray(values, dtype=float)
        scalar_input = query.ndim == 0
        query_1d = np.atleast_1d(query)
        if self.event_times.size == 0:
            result = np.ones_like(query_1d, dtype=float)
        else:
            side = "left" if left_limit else "right"
            indices = np.searchsorted(self.event_times, query_1d, side=side) - 1
            result = np.ones_like(query_1d, dtype=float)
            valid = indices >= 0
            result[valid] = self.survival_after[indices[valid]]
        if scalar_input:
            return float(result[0])
        return result.reshape(query.shape)


def fit_censoring_km(train_times: np.ndarray, train_events: np.ndarray) -> KaplanMeier:
    censoring_events = 1 - np.asarray(train_events, dtype=int)
    return KaplanMeier.fit(np.asarray(train_times, dtype=float), censoring_events)


def harrell_c_index(times: np.ndarray, events: np.ndarray, risks: np.ndarray) -> float:
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    risks = np.asarray(risks, dtype=float)
    concordant = 0.0
    comparable = 0.0
    for i in range(len(times)):
        if events[i] != 1:
            continue
        mask = times > times[i]
        if not np.any(mask):
            continue
        differences = risks[i] - risks[mask]
        concordant += np.sum(differences > 0) + 0.5 * np.sum(differences == 0)
        comparable += int(np.sum(mask))
    return float(concordant / comparable) if comparable > 0 else float("nan")


def cumulative_dynamic_auc(
    times: np.ndarray,
    events: np.ndarray,
    risks: np.ndarray,
    horizon: float,
    censoring_km: KaplanMeier,
    epsilon: float = 1e-8,
) -> float:
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    risks = np.asarray(risks, dtype=float)
    case_indices = np.flatnonzero((events == 1) & (times <= horizon))
    control_indices = np.flatnonzero(times > horizon)
    if case_indices.size == 0 or control_indices.size == 0:
        return float("nan")

    g_cases = np.clip(censoring_km.predict(times[case_indices], left_limit=True), epsilon, None)
    g_horizon = float(np.clip(censoring_km.predict(horizon), epsilon, None))
    case_weights = 1.0 / g_cases
    control_weights = np.full(control_indices.shape, 1.0 / g_horizon, dtype=float)

    total = 0.0
    weight_total = 0.0
    for local_i, case_index in enumerate(case_indices):
        differences = risks[case_index] - risks[control_indices]
        scores = (differences > 0).astype(float) + 0.5 * (differences == 0)
        weights = case_weights[local_i] * control_weights
        total += float(np.sum(weights * scores))
        weight_total += float(np.sum(weights))
    return total / weight_total if weight_total > 0 else float("nan")


def ipcw_brier_score(
    times: np.ndarray,
    events: np.ndarray,
    survival_probability: np.ndarray,
    horizon: float,
    censoring_km: KaplanMeier,
    epsilon: float = 1e-8,
) -> float:
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    survival_probability = np.asarray(survival_probability, dtype=float)

    observed_before = (times <= horizon) & (events == 1)
    observed_after = times > horizon
    score = np.zeros_like(times, dtype=float)
    if np.any(observed_before):
        g_t = np.clip(
            censoring_km.predict(times[observed_before], left_limit=True), epsilon, None
        )
        score[observed_before] = survival_probability[observed_before] ** 2 / g_t
    if np.any(observed_after):
        g_h = float(np.clip(censoring_km.predict(horizon), epsilon, None))
        score[observed_after] = (1.0 - survival_probability[observed_after]) ** 2 / g_h
    return float(np.mean(score))


def integrated_brier_score(horizons: np.ndarray, brier_scores: np.ndarray) -> float:
    horizons = np.asarray(horizons, dtype=float)
    scores = np.asarray(brier_scores, dtype=float)
    valid = np.isfinite(scores)
    if np.sum(valid) < 2:
        return float("nan")
    h = horizons[valid]
    s = scores[valid]
    return float(np.trapezoid(s, h) / (h[-1] - h[0]))


def event_only_errors(
    times: np.ndarray, events: np.ndarray, predicted_rmst: np.ndarray
) -> dict[str, float]:
    mask = np.asarray(events, dtype=int) == 1
    if not np.any(mask):
        return {"event_mae_years": float("nan"), "event_rmse_years": float("nan")}
    errors = np.asarray(predicted_rmst, dtype=float)[mask] - np.asarray(times, dtype=float)[mask]
    return {
        "event_mae_years": float(np.mean(np.abs(errors))),
        "event_rmse_years": float(np.sqrt(np.mean(errors**2))),
    }


def calibration_table(
    times: np.ndarray,
    events: np.ndarray,
    predicted_risk: np.ndarray,
    horizon: float,
    bins: int = 5,
) -> tuple[pd.DataFrame, float]:
    frame = pd.DataFrame(
        {
            "time": np.asarray(times, dtype=float),
            "event": np.asarray(events, dtype=int),
            "predicted_risk": np.asarray(predicted_risk, dtype=float),
        }
    )
    frame["bin"] = pd.qcut(
        frame["predicted_risk"].rank(method="first"), q=min(bins, len(frame)), labels=False
    )
    rows: list[dict[str, Any]] = []
    for bin_id, group in frame.groupby("bin", sort=True):
        failure_km = KaplanMeier.fit(group["time"].to_numpy(), group["event"].to_numpy())
        observed_risk = 1.0 - float(failure_km.predict(horizon))
        rows.append(
            {
                "bin": int(bin_id),
                "count": int(len(group)),
                "mean_predicted_risk": float(group["predicted_risk"].mean()),
                "observed_risk": observed_risk,
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return table, float("nan")
    weights = table["count"].to_numpy(dtype=float) / table["count"].sum()
    ece = float(
        np.sum(
            weights
            * np.abs(
                table["mean_predicted_risk"].to_numpy()
                - table["observed_risk"].to_numpy()
            )
        )
    )
    return table, ece


def evaluate_survival_predictions(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    survival_matrix: np.ndarray,
    horizons: np.ndarray,
    predicted_rmst: np.ndarray,
    calibration_bins: int = 5,
) -> tuple[dict[str, Any], pd.DataFrame]:
    horizons = np.asarray(horizons, dtype=float)
    survival_matrix = np.asarray(survival_matrix, dtype=float)
    if survival_matrix.shape != (len(test_times), len(horizons)):
        raise ValueError("survival_matrix must have shape [n_samples, n_horizons]")
    censoring_km = fit_censoring_km(train_times, train_events)
    risks_at_horizons = 1.0 - survival_matrix
    c_index = harrell_c_index(test_times, test_events, -np.asarray(predicted_rmst))
    aucs = np.asarray(
        [
            cumulative_dynamic_auc(
                test_times,
                test_events,
                risks_at_horizons[:, index],
                horizon,
                censoring_km,
            )
            for index, horizon in enumerate(horizons)
        ],
        dtype=float,
    )
    briers = np.asarray(
        [
            ipcw_brier_score(
                test_times,
                test_events,
                survival_matrix[:, index],
                horizon,
                censoring_km,
            )
            for index, horizon in enumerate(horizons)
        ],
        dtype=float,
    )
    errors = event_only_errors(test_times, test_events, predicted_rmst)
    calibration, ece = calibration_table(
        test_times,
        test_events,
        risks_at_horizons[:, -1],
        horizons[-1],
        bins=calibration_bins,
    )
    metrics: dict[str, Any] = {
        "c_index": c_index,
        "integrated_brier_score": integrated_brier_score(horizons, briers),
        "calibration_error": ece,
        **errors,
        "horizons_years": horizons.tolist(),
        "time_dependent_auc": aucs.tolist(),
        "brier_score": briers.tolist(),
        "auc_at_last_horizon": float(aucs[-1]),
        "brier_at_last_horizon": float(briers[-1]),
    }
    return metrics, calibration


def bootstrap_intervals(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    survival_matrix: np.ndarray,
    horizons: np.ndarray,
    predicted_rmst: np.ndarray,
    repetitions: int = 600,
    seed: int = 2026,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(test_times)
    c_values: list[float] = []
    ibs_values: list[float] = []
    for _ in range(repetitions):
        indices = rng.integers(0, n, size=n)
        try:
            metrics, _ = evaluate_survival_predictions(
                train_times=train_times,
                train_events=train_events,
                test_times=np.asarray(test_times)[indices],
                test_events=np.asarray(test_events)[indices],
                survival_matrix=np.asarray(survival_matrix)[indices],
                horizons=horizons,
                predicted_rmst=np.asarray(predicted_rmst)[indices],
            )
            if np.isfinite(metrics["c_index"]):
                c_values.append(float(metrics["c_index"]))
            if np.isfinite(metrics["integrated_brier_score"]):
                ibs_values.append(float(metrics["integrated_brier_score"]))
        except ValueError:
            continue

    def interval(values: list[float]) -> list[float]:
        if not values:
            return [float("nan"), float("nan")]
        return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]

    return {
        "c_index_95_ci": interval(c_values),
        "integrated_brier_score_95_ci": interval(ibs_values),
        "successful_c_index_resamples": len(c_values),
        "successful_ibs_resamples": len(ibs_values),
    }
