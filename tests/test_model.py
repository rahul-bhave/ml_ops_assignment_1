import json

import joblib
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import config, evaluate, train
from src.data import split_xy
from src.predict import predict_records, to_frame


def test_pipeline_learns_signal(fitted_pipeline, clean_df):
    X, y = split_xy(clean_df)
    assert roc_auc_score(y, fitted_pipeline.predict_proba(X)[:, 1]) > 0.85


def test_pipeline_survives_joblib_round_trip(fitted_pipeline, clean_df, tmp_path):
    X, _ = split_xy(clean_df)
    joblib.dump(fitted_pipeline, tmp_path / "m.joblib")
    reloaded = joblib.load(tmp_path / "m.joblib")
    assert np.allclose(reloaded.predict_proba(X), fitted_pipeline.predict_proba(X))


def test_predict_records_contract(fitted_pipeline, sample_patient):
    result = predict_records(fitted_pipeline, [sample_patient])[0]
    assert result["prediction"] in (0, 1)
    assert 0.5 <= result["confidence"] <= 1.0
    assert 0.0 <= result["probability_disease"] <= 1.0


def test_predict_handles_missing_optional_fields(fitted_pipeline, sample_patient):
    partial = {k: v for k, v in sample_patient.items() if k not in ("ca", "thal")}
    assert to_frame([partial]).isna().sum().sum() == 2
    assert predict_records(fitted_pipeline, [partial])[0]["prediction"] in (0, 1)


def test_metrics_helper_perfect_scores():
    metrics = evaluate.classification_metrics([0, 1, 1, 0], [0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert metrics == pytest.approx({"accuracy": 1, "precision": 1, "recall": 1, "f1": 1, "roc_auc": 1})


def test_training_run_end_to_end(tmp_path):
    """Quick grid: checks tracking, model selection and the packaged artefacts."""
    outcome = train.run(
        quick=True,
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        model_dir=tmp_path / "models",
        report_dir=tmp_path / "reports",
        register=False,
    )
    assert outcome["best"] in {"logistic_regression", "random_forest"}
    assert len(outcome["comparison"]) == 2

    metadata = json.loads((tmp_path / "models" / "metadata.json").read_text())
    assert metadata["features"] == config.FEATURES
    assert metadata["test_metrics"]["test_roc_auc"] > 0.8

    model = joblib.load(tmp_path / "models" / "model.joblib")
    assert predict_records(model, [metadata["sample_input"]])[0]["prediction"] in (0, 1)
    assert (tmp_path / "reports" / "model_comparison.csv").exists()
