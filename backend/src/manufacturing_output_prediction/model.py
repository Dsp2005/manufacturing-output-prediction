"""Model creation, training, and interpretation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from manufacturing_output_prediction.constants import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass
class ModelArtifacts:
    pipeline: Pipeline
    metrics: dict[str, float]
    coefficients: pd.DataFrame
    predictions: np.ndarray


def build_preprocessor() -> ColumnTransformer:
    """Create the preprocessing transformer used for training and inference."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="error", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline() -> Pipeline:
    """Create the full regression pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", LinearRegression()),
        ]
    )


def evaluate_predictions(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Compute regression metrics for the model."""
    mse = mean_squared_error(y_true, predictions)
    return {
        "rmse": float(np.sqrt(mse)),
        "mse": float(mse),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
    }


def extract_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Map the learned coefficients back to transformed feature names."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor: LinearRegression = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    coefficients = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": regressor.coef_,
            "abs_coefficient": np.abs(regressor.coef_),
        }
    )
    return coefficients.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> ModelArtifacts:
    """Fit the regression pipeline and return metrics and interpretation artifacts."""
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = evaluate_predictions(y_test, predictions)
    coefficients = extract_coefficients(pipeline)
    return ModelArtifacts(
        pipeline=pipeline,
        metrics=metrics,
        coefficients=coefficients,
        predictions=predictions,
    )
