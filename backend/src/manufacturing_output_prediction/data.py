"""Data loading and validation helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from manufacturing_output_prediction.constants import REQUIRED_COLUMNS, TARGET_COLUMN, TIMESTAMP_COLUMN


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the dataset and validate required columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    dataframe = pd.read_csv(path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    return dataframe


def split_features_target(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the full dataframe into model features and target."""
    features = dataframe.drop(columns=[TARGET_COLUMN, TIMESTAMP_COLUMN], errors="ignore")
    target = dataframe[TARGET_COLUMN]
    return features, target
