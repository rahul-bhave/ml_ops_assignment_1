"""Send realistic traffic to the API so the Grafana dashboard has data.

    python scripts/load_test.py --url http://127.0.0.1:8000 --requests 300

Rows are sampled from the cleaned dataset; a few are pushed outside the
training range and a few are invalid, to exercise the drift and 4xx panels.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "processed" / "heart_clean.csv"
INT_FIELDS = {"sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}


def load_patients() -> list[dict]:
    patients = []
    with DATA.open() as handle:
        for row in csv.DictReader(handle):
            row.pop("target", None)
            patient = {}
            for key, value in row.items():
                if value == "":
                    patient[key] = None
                else:
                    patient[key] = int(float(value)) if key in INT_FIELDS else float(value)
            patients.append(patient)
    return patients


def post(url: str, payload: dict) -> int:
    request = urllib.request.Request(
        f"{url.rstrip('/')}/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate traffic against /predict")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--delay", type=float, default=0.05, help="seconds between requests")
    args = parser.parse_args()

    random.seed(7)
    patients = load_patients()
    statuses: Counter = Counter()
    for _ in range(args.requests):
        patient = dict(random.choice(patients))
        roll = random.random()
        if roll < 0.08:
            patient["chol"] = 650  # valid, but beyond the training maximum
        elif roll < 0.12:
            patient["cp"] = 9  # invalid -> 422
        statuses[post(args.url, patient)] += 1
        time.sleep(args.delay)
    print(dict(statuses))
