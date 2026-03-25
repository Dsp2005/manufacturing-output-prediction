"""Reporting utilities for EDA, metrics, and recommendation outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

MPL_CONFIG_DIR = Path(os.getenv("MPLCONFIGDIR", ".mplconfig"))
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_CONFIG_DIR)

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from manufacturing_output_prediction.constants import MODEL_FEATURES, NUMERIC_FEATURES

sns.set_theme(style="whitegrid")


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_metrics(metrics: dict[str, float], reports_dir: str | Path) -> Path:
    reports_path = ensure_directory(reports_dir)
    output_path = reports_path / "metrics.json"
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return output_path


def save_eda_summary(dataframe: pd.DataFrame, reports_dir: str | Path) -> Path:
    reports_path = ensure_directory(reports_dir)
    missing_counts = dataframe.isna().sum()
    summary_lines = [
        "# EDA Summary",
        "",
        f"- Records: {len(dataframe)}",
        f"- Features used for modelling: {len(MODEL_FEATURES)}",
        "",
        "## Missing Values",
        "",
    ]
    for column, count in missing_counts.items():
        summary_lines.append(f"- `{column}`: {int(count)}")

    summary_lines.extend(
        [
            "",
            "## Numeric Highlights",
            "",
            "```",
            dataframe[NUMERIC_FEATURES + ["Parts_Per_Hour"]]
            .describe()
            .round(3)
            .to_string(),
            "```",
        ]
    )

    output_path = reports_path / "eda_summary.md"
    output_path.write_text("\n".join(summary_lines), encoding="utf-8")
    return output_path


def save_model_evaluation(
    metrics: dict[str, float],
    coefficients: pd.DataFrame,
    reports_dir: str | Path,
) -> Path:
    reports_path = ensure_directory(reports_dir)
    top_drivers = coefficients.head(10)[["feature", "coefficient"]].copy()
    lines = [
        "# Model Evaluation",
        "",
        "## Regression Metrics",
        "",
        f"- RMSE: {metrics['rmse']:.4f}",
        f"- MSE: {metrics['mse']:.4f}",
        f"- MAE: {metrics['mae']:.4f}",
        f"- R²: {metrics['r2']:.4f}",
        "",
        "## Interpretation",
        "",
        "Top transformed features by absolute coefficient magnitude:",
        "",
        "```",
        top_drivers.to_string(index=False),
        "```",
        "",
        "Classification metrics from the original brief are intentionally omitted because the model predicts a continuous target rather than a class label.",
    ]
    output_path = reports_path / "model_evaluation.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def save_recommendations(
    coefficients: pd.DataFrame,
    metrics: dict[str, float],
    reports_dir: str | Path,
) -> Path:
    reports_path = ensure_directory(reports_dir)
    strongest = coefficients.head(5)["feature"].tolist()
    lines = [
        "# Recommendations",
        "",
        "## Key Findings",
        "",
        f"- The current linear regression baseline achieved an R² of {metrics['r2']:.3f} and an RMSE of {metrics['rmse']:.3f}.",
        f"- The most influential transformed features in the current model are: {', '.join(strongest)}.",
        "",
        "## Operational Guidance",
        "",
        "- Monitor the highest-impact process variables each shift and compare live settings against the ranges associated with stronger output.",
        "- Use the prediction service to test candidate machine settings before scheduling production runs.",
        "- Flag machines whose actual hourly output deviates materially from predicted output for maintenance or operator review.",
        "- Re-train the model whenever a new material grade, machine type, or process policy is introduced.",
    ]
    output_path = reports_path / "recommendations.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def generate_visual_reports(
    dataframe: pd.DataFrame,
    actual: pd.Series,
    predicted: pd.Series,
    reports_dir: str | Path,
) -> list[Path]:
    reports_path = ensure_directory(reports_dir)
    figures_dir = ensure_directory(reports_path / "figures")
    created_files: list[Path] = []

    correlation_path = figures_dir / "correlation_heatmap.png"
    correlation_matrix = dataframe[NUMERIC_FEATURES + ["Parts_Per_Hour"]].corr(numeric_only=True)
    plt.figure(figsize=(11, 8))
    sns.heatmap(correlation_matrix, cmap="coolwarm", center=0)
    plt.title("Numeric Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(correlation_path, dpi=200)
    plt.close()
    created_files.append(correlation_path)

    actual_vs_predicted_path = figures_dir / "actual_vs_predicted.png"
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=actual, y=predicted)
    plt.xlabel("Actual Parts Per Hour")
    plt.ylabel("Predicted Parts Per Hour")
    plt.title("Actual vs Predicted Output")
    plt.tight_layout()
    plt.savefig(actual_vs_predicted_path, dpi=200)
    plt.close()
    created_files.append(actual_vs_predicted_path)

    residuals_path = figures_dir / "residuals_distribution.png"
    residuals = actual - predicted
    plt.figure(figsize=(8, 6))
    sns.histplot(residuals, kde=True)
    plt.xlabel("Residual")
    plt.title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(residuals_path, dpi=200)
    plt.close()
    created_files.append(residuals_path)

    return created_files
