"""Load the raw UCI file and turn it into the cleaned modelling table.

Run as a script to (re)create data/processed/heart_clean.csv:
    python -m src.data
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)

# Plausible physiological ranges; anything outside is treated as a data error.
VALID_RANGES = {
    "age": (1, 120),
    "trestbps": (50, 260),
    "chol": (80, 700),
    "thalach": (40, 250),
    "oldpeak": (0, 10),
    "ca": (0, 3),
}


def load_raw(path: Path | str = config.RAW_FILE) -> pd.DataFrame:
    """Read the header-less raw file; '?' marks a missing value."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/download_data.py` first")
    return pd.read_csv(path, header=None, names=config.RAW_COLUMNS, na_values="?")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy frame: numeric dtypes, binary target, impossible values set to NaN.

    Missing values are deliberately *kept* as NaN. Imputation lives inside the
    sklearn pipeline so it is learned on training folds only (no leakage) and
    is applied identically at inference time.
    """
    missing = set(config.RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"raw data is missing columns: {sorted(missing)}")

    df = raw[config.RAW_COLUMNS].apply(pd.to_numeric, errors="coerce")

    # num is 0 (no disease) or 1-4 (increasing severity) -> binary target.
    df = df.dropna(subset=["num"])
    df[config.TARGET] = (df["num"] > 0).astype(int)
    df = df.drop(columns="num")

    for column, (low, high) in VALID_RANGES.items():
        bad = df[column].notna() & ~df[column].between(low, high)
        if bad.any():
            log.warning("%d out-of-range value(s) in %s set to NaN", int(bad.sum()), column)
            df.loc[bad, column] = np.nan

    for column, levels in config.CATEGORY_LEVELS.items():
        df.loc[~df[column].isin(levels), column] = np.nan
    for column in config.BINARY_FEATURES:
        df.loc[~df[column].isin([0, 1]), column] = np.nan

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) != before:
        log.info("dropped %d duplicate row(s)", before - len(df))

    return df[config.FEATURES + [config.TARGET]]


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[config.FEATURES], df[config.TARGET]


def load_clean(path: Path | str = config.CLEAN_FILE) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return prepare()
    return pd.read_csv(path)


def prepare(raw_path: Path | str = config.RAW_FILE, out_path: Path | str = config.CLEAN_FILE) -> pd.DataFrame:
    df = clean(load_raw(raw_path))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    log.info("wrote %d rows x %d columns to %s", *df.shape, out_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    frame = prepare()
    print(frame.isna().sum()[lambda s: s > 0].to_string() or "no missing values")
    print(frame[config.TARGET].value_counts().to_string())
