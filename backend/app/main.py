"""FastAPI service for manufacturing output prediction."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from manufacturing_output_prediction.constants import (
    DAY_VALUES,
    MACHINE_TYPE_VALUES,
    MATERIAL_GRADE_VALUES,
    MODEL_FEATURES,
    MODEL_VERSION,
    SHIFT_VALUES,
)

APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_MODEL_PATH = BACKEND_DIR / "models" / "linear_regression_pipeline.joblib"
STATIC_DIR = PROJECT_ROOT / "frontend"


class PredictionFeatures(BaseModel):
    """Input schema for manufacturing predictions."""

    model_config = ConfigDict(populate_by_name=True)

    injection_temperature: float = Field(alias="Injection_Temperature")
    injection_pressure: float = Field(alias="Injection_Pressure")
    cycle_time: float = Field(alias="Cycle_Time")
    cooling_time: float = Field(alias="Cooling_Time")
    material_viscosity: float = Field(alias="Material_Viscosity")
    ambient_temperature: float = Field(alias="Ambient_Temperature")
    machine_age: float = Field(alias="Machine_Age")
    operator_experience: float = Field(alias="Operator_Experience")
    maintenance_hours: float = Field(alias="Maintenance_Hours")
    shift: Literal["Day", "Night", "Evening"] = Field(alias="Shift")
    machine_type: Literal["Type_A", "Type_B"] = Field(alias="Machine_Type")
    material_grade: Literal["Economy", "Standard", "Premium"] = Field(alias="Material_Grade")
    day_of_week: Literal[
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ] = Field(alias="Day_of_Week")
    temperature_pressure_ratio: float = Field(alias="Temperature_Pressure_Ratio")
    total_cycle_time: float = Field(alias="Total_Cycle_Time")
    efficiency_score: float = Field(alias="Efficiency_Score")
    machine_utilization: float = Field(alias="Machine_Utilization")


class BatchPredictionRequest(BaseModel):
    records: list[PredictionFeatures]


class PredictionResponse(BaseModel):
    predicted_parts_per_hour: float
    model_version: str


class BatchPredictionResponse(BaseModel):
    predictions: list[float]
    count: int
    model_version: str


app = FastAPI(
    title="Manufacturing Output Predictor",
    version=MODEL_VERSION,
    description="Predict hourly output for injection molding equipment using a trained linear regression pipeline.",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def get_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))


@lru_cache(maxsize=1)
def load_model():
    model_path = get_model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Train the model before serving predictions."
        )
    return joblib.load(model_path)


def _to_dataframe(records: list[PredictionFeatures]) -> pd.DataFrame:
    payload = [record.model_dump(by_alias=True) for record in records]
    dataframe = pd.DataFrame(payload)
    return dataframe[MODEL_FEATURES]


@app.get("/health")
def health() -> dict[str, str]:
    try:
        load_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict", response_model=PredictionResponse)
def predict(record: PredictionFeatures) -> PredictionResponse:
    try:
        model = load_model()
        prediction = float(model.predict(_to_dataframe([record]))[0])
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return PredictionResponse(
        predicted_parts_per_hour=prediction,
        model_version=MODEL_VERSION,
    )


@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    try:
        model = load_model()
        predictions = model.predict(_to_dataframe(request.records)).tolist()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return BatchPredictionResponse(
        predictions=[float(value) for value in predictions],
        count=len(predictions),
        model_version=MODEL_VERSION,
    )
