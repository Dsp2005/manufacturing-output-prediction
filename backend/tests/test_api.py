from __future__ import annotations

import importlib

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from manufacturing_output_prediction.data import split_features_target
from manufacturing_output_prediction.model import train_model


@pytest.fixture
def trained_model_path(tmp_path, sample_dataset):
    features, target = split_features_target(sample_dataset)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    artifacts = train_model(X_train, y_train, X_test, y_test)
    model_path = tmp_path / "linear_regression_pipeline.joblib"
    joblib.dump(artifacts.pipeline, model_path)
    return model_path


@pytest.fixture
def client(monkeypatch, trained_model_path):
    monkeypatch.setenv("MODEL_PATH", str(trained_model_path))
    import app.main as main_module

    importlib.reload(main_module)
    main_module.load_model.cache_clear()
    return TestClient(main_module.app)


@pytest.fixture
def valid_payload(sample_dataset) -> dict:
    row = sample_dataset.dropna().drop(columns=["Timestamp", "Parts_Per_Hour"]).iloc[0]
    return row.to_dict()


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root_serves_frontend(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Manufacturing Output Predictor" in response.text


def test_predict_single_record(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    body = response.json()

    assert response.status_code == 200
    assert "predicted_parts_per_hour" in body
    assert isinstance(body["predicted_parts_per_hour"], float)


def test_predict_batch_records(client, valid_payload):
    response = client.post("/predict-batch", json={"records": [valid_payload, valid_payload]})
    body = response.json()

    assert response.status_code == 200
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_predict_rejects_unknown_category(client, valid_payload):
    payload = dict(valid_payload)
    payload["Shift"] = "Late"

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_missing_field(client, valid_payload):
    payload = dict(valid_payload)
    payload.pop("Cycle_Time")

    response = client.post("/predict", json=payload)
    assert response.status_code == 422
