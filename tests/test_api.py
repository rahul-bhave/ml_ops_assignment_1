import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(model_files):
    import api.app as service

    service.MODEL_PATH = model_files / "model.joblib"
    service.METADATA_PATH = model_files / "metadata.json"
    with TestClient(service.app) as test_client:
        yield test_client


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200


def test_predict_returns_prediction_and_confidence(client, sample_patient):
    response = client.post("/predict", json=sample_patient)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("heart_disease", "no_heart_disease")
    assert 0.5 <= body["confidence"] <= 1.0
    assert body["model_name"] == "test_logreg"
    assert response.headers["x-request-id"] == body["request_id"]


def test_predict_accepts_missing_ca_and_thal(client, sample_patient):
    sample_patient.pop("ca")
    sample_patient["thal"] = None
    assert client.post("/predict", json=sample_patient).status_code == 200


@pytest.mark.parametrize(
    "field, value",
    [("age", -5), ("cp", 9), ("sex", 2), ("chol", "high"), ("thal", 5)],
)
def test_predict_rejects_invalid_values(client, sample_patient, field, value):
    sample_patient[field] = value
    assert client.post("/predict", json=sample_patient).status_code == 422


def test_predict_rejects_missing_and_unknown_fields(client, sample_patient):
    without_age = {k: v for k, v in sample_patient.items() if k != "age"}
    assert client.post("/predict", json=without_age).status_code == 422
    assert client.post("/predict", json={**sample_patient, "bmi": 30}).status_code == 422


def test_metrics_endpoint_counts_predictions(client, sample_patient):
    client.post("/predict", json=sample_patient)
    text = client.get("/metrics").text
    assert "heart_api_predictions_total" in text
    assert 'heart_api_requests_total{method="POST",path="/predict",status="200"}' in text
    assert "heart_api_request_duration_seconds_bucket" in text


def test_out_of_training_range_is_counted(client, sample_patient):
    sample_patient["chol"] = 690  # valid for the schema, beyond anything in training data
    client.post("/predict", json=sample_patient)
    assert 'heart_api_out_of_training_range_total{feature="chol"}' in client.get("/metrics").text


def test_model_info(client):
    assert client.get("/model-info").json()["model_name"] == "test_logreg"
