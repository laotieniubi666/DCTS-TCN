from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete DCTS-TCN workflow.")
    parser.add_argument("--input-csv", default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--cohort-dir", default="data/processed")
    parser.add_argument("--output-dir", default="outputs/dcts_tcn")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args()

    input_csv = args.input_csv or "data/raw/water_main_breaks.csv"
    if args.input_csv is None:
        run([sys.executable, "scripts/download_data.py", "--output", input_csv])
    run(
        [
            sys.executable,
            "scripts/prepare_data.py",
            "--input-csv",
            input_csv,
            "--config",
            args.config,
            "--output-dir",
            args.cohort_dir,
        ]
    )
    train_command = [
        sys.executable,
        "scripts/train_model.py",
        "--cohort-dir",
        args.cohort_dir,
        "--config",
        args.config,
        "--output-dir",
        args.output_dir,
    ]
    if args.skip_bootstrap:
        train_command.append("--skip-bootstrap")
    run(train_command)
    if not args.skip_baselines:
        run(
            [
                sys.executable,
                "scripts/train_baselines.py",
                "--cohort-dir",
                args.cohort_dir,
                "--config",
                args.config,
                "--output-dir",
                "outputs/baselines",
            ]
        )
    run(
        [
            sys.executable,
            "scripts/make_figures.py",
            "--cohort-dir",
            args.cohort_dir,
            "--run-dir",
            args.output_dir,
            "--output-dir",
            "outputs/figures",
        ]
    )


if __name__ == "__main__":
    main()
