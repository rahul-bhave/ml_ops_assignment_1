"""Inference helpers shared by the API and the command line.

    python -m src.predict --json '{"age": 63, "sex": 1, ...}'
    python -m src.predict --csv data/processed/heart_clean.csv --out predictions.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src import config

LABELS = {0: "no_heart_disease", 1: "heart_disease"}


def load_model(path: Path | str = config.MODEL_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m src.train` first")
    return joblib.load(path)


def to_frame(records: list[dict], features: list[str] = config.FEATURES) -> pd.DataFrame:
    """Order columns as at training time; absent optional fields become NaN (imputed)."""
    return pd.DataFrame(records).reindex(columns=features).astype(float)


def predict_records(model, records: list[dict], features: list[str] = config.FEATURES) -> list[dict]:
    frame = to_frame(records, features)
    proba = model.predict_proba(frame)[:, 1]
    output = []
    for p in proba:
        prediction = int(p >= 0.5)
        output.append(
            {
                "prediction": prediction,
                "label": LABELS[prediction],
                "probability_disease": round(float(p), 4),
                "confidence": round(float(p if prediction else 1 - p), 4),
            }
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score patients with the packaged model")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", help="one patient as a JSON object")
    group.add_argument("--csv", help="CSV file with the feature columns")
    parser.add_argument("--out", help="where to write predictions for --csv")
    args = parser.parse_args()

    pipeline = load_model()
    if args.json:
        print(json.dumps(predict_records(pipeline, [json.loads(args.json)])[0], indent=2))
    else:
        data = pd.read_csv(args.csv)
        scored = pd.concat([data, pd.DataFrame(predict_records(pipeline, data.to_dict("records")))], axis=1)
        if args.out:
            scored.to_csv(args.out, index=False)
            print(f"wrote {len(scored)} rows to {args.out}")
        else:
            print(scored.head(10).to_string(index=False))
