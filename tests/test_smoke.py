from __future__ import annotations

from pathlib import Path

import yaml

from dcts_tcn.data import prepare_cohort, save_cohort
from dcts_tcn.figures import generate_standard_figures
from dcts_tcn.synthetic import make_synthetic_break_records
from dcts_tcn.training import evaluate_checkpoint, train_dcts_tcn


def test_short_end_to_end_run(tmp_path: Path) -> None:
    raw = make_synthetic_break_records(tmp_path / "synthetic.csv", assets=20, seed=123)
    bundle = prepare_cohort(raw)
    assert set(bundle.metadata["split"]) == {"train", "validation", "test"}
    cohort_dir = tmp_path / "cohort"
    save_cohort(bundle, cohort_dir)

    config = {
        "seed": 123,
        "model": {
            "temporal_channels": 4,
            "kernel_size": 3,
            "dilations": [1],
            "dropout": 0.0,
            "fusion_hidden": 8,
            "latent_dim": 4,
            "mixture_components": 2,
            "minimum_velocity": 0.2,
            "minimum_shape": 0.45,
            "log_scale_min": -2.5,
            "log_scale_max": 4.2,
            "scale_min": 0.05,
            "scale_max": 80.0,
        },
        "training": {
            "learning_rate": 0.0015,
            "weight_decay": 0.0002,
            "batch_size": 256,
            "gradient_clip": 5.0,
            "max_epochs": 1,
            "early_stopping_patience": 1,
            "num_workers": 0,
            "device": "cpu",
        },
        "evaluation": {
            "horizons_years": [1, 2, 3, 4, 5],
            "rmst_horizon_years": 10.0,
            "rmst_step_years": 0.5,
            "calibration_bins": 3,
            "bootstrap_repetitions": 5,
        },
    }
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run_dir = tmp_path / "run"
    checkpoint = train_dcts_tcn(cohort_dir, config_path, run_dir)
    assert checkpoint.exists()
    metrics = evaluate_checkpoint(cohort_dir, checkpoint, run_dir, bootstrap=False)
    assert "c_index" in metrics
    assert (run_dir / "test_predictions.csv").exists()
    assert (run_dir / "metrics.json").exists()
    figure_paths = generate_standard_figures(cohort_dir, run_dir, tmp_path / "figures")
    assert len(figure_paths) == 5
    assert all(path.exists() for path in figure_paths)
