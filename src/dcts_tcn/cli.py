from __future__ import annotations

import argparse
from pathlib import Path

from .baselines import run_baselines
from .data import download_arcgis_breaks, prepare_cohort, save_cohort
from .figures import generate_standard_figures
from .training import evaluate_checkpoint, train_dcts_tcn
from .utils import load_yaml


def download_main() -> None:
    parser = argparse.ArgumentParser(description="Download Kitchener water-main break records.")
    parser.add_argument("--output", default="data/raw/water_main_breaks.csv")
    parser.add_argument("--url", default=None)
    args = parser.parse_args()
    kwargs = {"output_csv": args.output}
    if args.url:
        kwargs["query_url"] = args.url
    path = download_arcgis_breaks(**kwargs)
    print(path)


def prepare_main() -> None:
    parser = argparse.ArgumentParser(description="Build the origin-safe recurrent survival cohort.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_yaml(args.config)
    data_config = config["data"]
    bundle = prepare_cohort(
        input_csv=args.input_csv,
        closure_date=str(data_config["closure_date"]),
        train_end_year=int(data_config["train_end_year"]),
        validation_end_year=int(data_config["validation_end_year"]),
        test_end_year=int(data_config["test_end_year"]),
        history_quarters=int(data_config["history_quarters"]),
        material_vocabulary=list(data_config["material_vocabulary"]),
    )
    path = save_cohort(bundle, args.output_dir)
    counts = bundle.metadata.groupby("split").size().to_dict()
    print(f"Saved {path}")
    print(f"Split counts: {counts}")


def train_main() -> None:
    parser = argparse.ArgumentParser(description="Train DCTS-TCN.")
    parser.add_argument("--cohort-dir", default="data/processed")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default="outputs/dcts_tcn")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args()
    checkpoint = train_dcts_tcn(args.cohort_dir, args.config, args.output_dir)
    print(f"Saved checkpoint: {checkpoint}")
    if not args.skip_evaluation:
        metrics = evaluate_checkpoint(
            args.cohort_dir,
            checkpoint,
            args.output_dir,
            bootstrap=not args.skip_bootstrap,
        )
        print(metrics)


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained DCTS-TCN checkpoint.")
    parser.add_argument("--cohort-dir", default="data/processed")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs/dcts_tcn")
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args()
    metrics = evaluate_checkpoint(
        args.cohort_dir,
        args.checkpoint,
        args.output_dir,
        bootstrap=not args.skip_bootstrap,
    )
    print(metrics)


def baselines_main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate comparison models.")
    parser.add_argument("--cohort-dir", default="data/processed")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default="outputs/baselines")
    parser.add_argument("--skip-xgboost", action="store_true")
    args = parser.parse_args()
    metrics = run_baselines(
        args.cohort_dir,
        args.config,
        args.output_dir,
        include_xgboost=not args.skip_xgboost,
    )
    print(metrics)


def figures_main() -> None:
    parser = argparse.ArgumentParser(description="Generate standard analysis figures.")
    parser.add_argument("--cohort-dir", default="data/processed")
    parser.add_argument("--run-dir", default="outputs/dcts_tcn")
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()
    paths = generate_standard_figures(args.cohort_dir, args.run_dir, args.output_dir)
    for path in paths:
        print(Path(path))
