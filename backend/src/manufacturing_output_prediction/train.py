"""CLI entrypoint for model training and report generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from manufacturing_output_prediction.data import load_dataset, split_features_target
from manufacturing_output_prediction.model import train_model
from manufacturing_output_prediction.reporting import (
    generate_visual_reports,
    save_eda_summary,
    save_metrics,
    save_model_evaluation,
    save_recommendations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the manufacturing output regression model.")
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="Path to the manufacturing dataset CSV file.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/linear_regression_pipeline.joblib"),
        help="Where to save the fitted pipeline artifact.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for generated reports and figures.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of rows reserved for the test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used for train/test splitting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataframe = load_dataset(args.data_path)
    features, target = split_features_target(dataframe)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    artifacts = train_model(X_train, y_train, X_test, y_test)

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts.pipeline, args.model_output)

    save_metrics(artifacts.metrics, args.reports_dir)
    save_eda_summary(dataframe, args.reports_dir)
    save_model_evaluation(artifacts.metrics, artifacts.coefficients, args.reports_dir)
    save_recommendations(artifacts.coefficients, artifacts.metrics, args.reports_dir)
    generate_visual_reports(dataframe, y_test, artifacts.predictions, args.reports_dir)

    print(f"Model saved to {args.model_output}")
    print(f"Reports saved to {args.reports_dir}")


if __name__ == "__main__":
    main()
