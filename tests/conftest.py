"""Shared fixtures. Tests never depend on a previously trained model on disk."""
from __future__ import annotations

import json

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

from src import config
from src.data import clean, load_raw, split_xy
from src.features import build_pipeline


@pytest.fixture(scope="session")
def raw_df():
    return load_raw()


@pytest.fixture(scope="session")
def clean_df(raw_df):
    return clean(raw_df)


@pytest.fixture(scope="session")
def fitted_pipeline(clean_df):
    X, y = split_xy(clean_df)
    return build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)


@pytest.fixture(scope="session")
def model_files(tmp_path_factory, fitted_pipeline, clean_df):
    folder = tmp_path_factory.mktemp("model")
    joblib.dump(fitted_pipeline, folder / "model.joblib")
    metadata = {
        "model_name": "test_logreg",
        "model_version": "test",
        "features": config.FEATURES,
        "training_ranges": {
            c: [float(clean_df[c].min()), float(clean_df[c].max())] for c in config.NUMERIC_FEATURES
        },
    }
    (folder / "metadata.json").write_text(json.dumps(metadata))
    return folder


@pytest.fixture()
def sample_patient():
    return {
        "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
        "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
    }
