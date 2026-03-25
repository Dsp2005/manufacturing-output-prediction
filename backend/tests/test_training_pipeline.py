from __future__ import annotations

import json

import pandas as pd
import pytest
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

def test_load_dataset_rejects_missing_columns(tmp_path, sample_dataset):
    dataset_path = tmp_path / "dataset.csv"
    sample_dataset.drop(columns=["Injection_Pressure"]).to_csv(dataset_path, index=False)

    with pytest.raises(ValueError, match="Injection_Pressure"):
        load_dataset(dataset_path)


def test_training_pipeline_generates_expected_outputs(tmp_path, sample_dataset):
    dataset_path = tmp_path / "dataset.csv"
    sample_dataset.to_csv(dataset_path, index=False)

    dataframe = load_dataset(dataset_path)
    features, target = split_features_target(dataframe)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )

    artifacts = train_model(X_train, y_train, X_test, y_test)

    metrics_path = save_metrics(artifacts.metrics, tmp_path / "reports")
    eda_path = save_eda_summary(dataframe, tmp_path / "reports")
    evaluation_path = save_model_evaluation(artifacts.metrics, artifacts.coefficients, tmp_path / "reports")
    recommendations_path = save_recommendations(artifacts.coefficients, artifacts.metrics, tmp_path / "reports")
    figures = generate_visual_reports(dataframe, y_test, pd.Series(artifacts.predictions), tmp_path / "reports")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(metrics) == {"rmse", "mse", "mae", "r2"}
    assert metrics["rmse"] >= 0
    assert artifacts.coefficients.shape[0] > 0
    assert eda_path.exists()
    assert evaluation_path.exists()
    assert recommendations_path.exists()
    assert len(figures) == 3
