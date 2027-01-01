"""Command line interface for the churn analytics pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train churn models, evaluate them, and export a retention queue."
    )
    parser.add_argument("--data", type=Path, required=True, help="Input customer CSV")
    parser.add_argument("--target", default="Churn", help="Binary churn target column (default: Churn)")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.50, help="Probability cutoff for holdout metrics (0 to 1)")
    parser.add_argument("--test-size", type=float, default=0.25, help="Fraction held out for evaluation (0.1 to 0.4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_pipeline(
        data_path=args.data,
        target=args.target,
        output_dir=args.output,
        threshold=args.threshold,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
