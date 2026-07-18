from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from dcts_tcn.synthetic import make_synthetic_break_records

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/synthetic_breaks.csv")
    parser.add_argument("--assets", type=int, default=180)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    path = make_synthetic_break_records(args.output, assets=args.assets, seed=args.seed)
    print(path)


if __name__ == "__main__":
    main()
