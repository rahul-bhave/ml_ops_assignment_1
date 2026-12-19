"""FastAPI service for the heart-disease classifier.

Endpoints
    GET  /health       liveness
    GET  /ready        readiness (model loaded)
    GET  /model-info   model metadata and training metrics
    POST /predict      JSON patient -> prediction + confidence
    GET  /metrics      Prometheus exposition format

Every request is written to stdout as one JSON log line, which is what
`kubectl logs` and any log shipper pick up.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from api.schemas import PatientFeatures, PredictionResponse

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", str(MODEL_PATH.with_name("metadata.json"))))
LABELS = {0: "no_heart_disease", 1: "heart_disease"}


# --------------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("heart_api")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    return logger


log = configure_logging()

# --------------------------------------------------------------------- metrics
REQUESTS = Counter("heart_api_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram(
    "heart_api_request_duration_seconds",
    "HTTP request latency",
    ["path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTIONS = Counter("heart_api_predictions_total", "Predictions served", ["label"])
PROBABILITY = Histogram(
    "heart_api_predicted_probability",
    "Distribution of predicted disease probability (watch for drift)",
    buckets=[i / 10 for i in range(1, 11)],
)
OUT_OF_RANGE = Counter(
    "heart_api_out_of_training_range_total",
    "Inputs outside the min/max seen during training, per feature",
    ["feature"],
)
MODEL_LOADED = Gauge("heart_api_model_loaded", "1 when a model is loaded", ["model_name", "model_version"])

STATE: dict = {"model": None, "metadata": {}}


def load_artifacts() -> None:
    STATE["model"] = joblib.load(MODEL_PATH)
    STATE["metadata"] = json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}
    meta = STATE["metadata"]
    MODEL_LOADED.labels(meta.get("model_name", "unknown"), str(meta.get("model_version", "unknown"))).set(1)
    log.info("model loaded", extra={"fields": {"event": "startup", "model_path": str(MODEL_PATH),
                                                "model_name": meta.get("model_name")}})


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        load_artifacts()
    except Exception:  # noqa: BLE001 - keep serving /health so the failure is visible
        log.exception("model failed to load", extra={"fields": {"event": "startup_failed"}})
    yield


app = FastAPI(
    title="Heart Disease Risk API",
    description="Predicts presence of heart disease from the 13 UCI Cleveland attributes.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def access_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex)
    request.state.request_id = request_id
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    finally:
        elapsed = time.perf_counter() - start
        # Use the route template, not the raw URL, to keep label cardinality bounded.
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        REQUESTS.labels(request.method, path, str(status)).inc()
        LATENCY.labels(path).observe(elapsed)
        if path != "/metrics":
            log.info("request", extra={"fields": {
                "event": "http_request", "request_id": request_id, "method": request.method,
                "path": request.url.path, "status": status, "duration_ms": round(elapsed * 1000, 2),
                "client": request.client.host if request.client else None,
            }})


@app.get("/", include_in_schema=False)
def root():
    return {"service": app.title, "docs": "/docs", "predict": "POST /predict", "metrics": "/metrics"}


@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
def ready():
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready"}


@app.get("/model-info", tags=["ops"])
def model_info():
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    keys = ("model_name", "model_version", "trained_at", "features", "best_params",
            "cv_metrics", "test_metrics", "environment")
    return {k: STATE["metadata"].get(k) for k in keys}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(patient: PatientFeatures, request: Request):
    model, meta = STATE["model"], STATE["metadata"]
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    payload = patient.model_dump()
    features = meta.get("features") or list(payload)
    frame = pd.DataFrame([payload]).reindex(columns=features).astype(float)

    for feature, (low, high) in meta.get("training_ranges", {}).items():
        value = payload.get(feature)
        if value is not None and not low <= value <= high:
            OUT_OF_RANGE.labels(feature).inc()

    probability = float(model.predict_proba(frame)[0, 1])
    prediction = int(probability >= 0.5)
    confidence = probability if prediction else 1 - probability

    PREDICTIONS.labels(LABELS[prediction]).inc()
    PROBABILITY.observe(probability)
    log.info("prediction", extra={"fields": {
        "event": "prediction", "request_id": request.state.request_id, "input": payload,
        "prediction": prediction, "probability_disease": round(probability, 4),
    }})

    return PredictionResponse(
        prediction=prediction,
        label=LABELS[prediction],
        confidence=round(confidence, 4),
        probability_disease=round(probability, 4),
        model_name=str(meta.get("model_name", "unknown")),
        model_version=str(meta.get("model_version", "unknown")),
        request_id=request.state.request_id,
    )
