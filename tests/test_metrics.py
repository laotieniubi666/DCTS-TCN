from __future__ import annotations

import numpy as np

from dcts_tcn.metrics import (
    KaplanMeier,
    evaluate_survival_predictions,
    harrell_c_index,
)


def test_kaplan_meier_supports_scalar_and_vector_queries() -> None:
    km = KaplanMeier.fit(np.array([1.0, 2.0, 3.0]), np.array([1, 0, 1]))
    assert isinstance(km.predict(2.0), float)
    values = km.predict(np.array([0.0, 1.0, 3.0]))
    assert values.shape == (3,)
    assert np.all(values[1:] <= values[:-1])


def test_harrell_concordance_known_order() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 1, 1, 0])
    risks = np.array([4.0, 3.0, 2.0, 1.0])
    assert harrell_c_index(times, events, risks) == 1.0


def test_censoring_aware_metric_bundle_is_finite() -> None:
    train_times = np.array([1.0, 1.5, 2.5, 3.0, 4.0, 5.0])
    train_events = np.array([1, 0, 1, 1, 0, 1])
    test_times = np.array([1.0, 2.0, 3.5, 5.0])
    test_events = np.array([1, 0, 1, 0])
    horizons = np.array([1.0, 2.0, 3.0, 4.0])
    survival = np.array(
        [
            [0.70, 0.45, 0.30, 0.20],
            [0.90, 0.75, 0.60, 0.50],
            [0.95, 0.85, 0.70, 0.55],
            [0.98, 0.95, 0.90, 0.85],
        ]
    )
    rmst = np.array([1.5, 3.5, 4.0, 7.0])
    metrics, calibration = evaluate_survival_predictions(
        train_times,
        train_events,
        test_times,
        test_events,
        survival,
        horizons,
        rmst,
        calibration_bins=2,
    )
    assert np.isfinite(metrics["c_index"])
    assert np.isfinite(metrics["integrated_brier_score"])
    assert len(metrics["time_dependent_auc"]) == len(horizons)
    assert not calibration.empty
