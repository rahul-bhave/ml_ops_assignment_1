import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import clean, load_raw, split_xy


def test_raw_file_shape(raw_df):
    assert raw_df.shape == (303, 14)
    assert list(raw_df.columns) == config.RAW_COLUMNS


def test_question_marks_become_nan(raw_df):
    assert raw_df["ca"].isna().sum() == 4
    assert raw_df["thal"].isna().sum() == 2
    assert all(pd.api.types.is_numeric_dtype(t) for t in raw_df.dtypes)


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.data")


def test_clean_schema_and_binary_target(clean_df):
    assert list(clean_df.columns) == config.FEATURES + [config.TARGET]
    assert set(clean_df[config.TARGET].unique()) == {0, 1}
    assert "num" not in clean_df.columns


def test_target_binarisation_matches_source(raw_df, clean_df):
    assert clean_df[config.TARGET].sum() == (raw_df["num"] > 0).sum() == 139


def test_clean_keeps_missing_for_pipeline_imputation(clean_df):
    # Imputation is the pipeline's job; cleaning must not silently fill values.
    assert clean_df["ca"].isna().sum() == 4


def test_clean_nulls_impossible_values():
    row = dict(zip(config.RAW_COLUMNS, [50, 1, 9, 130, 5000, 0, 0, 150, 0, 1.0, 1, 0, 3, 0], strict=True))
    out = clean(pd.DataFrame([row]))
    assert np.isnan(out.loc[0, "chol"])  # 5000 mg/dl is not physiological
    assert np.isnan(out.loc[0, "cp"])  # 9 is not a valid chest-pain code


def test_clean_drops_duplicates(raw_df):
    doubled = pd.concat([raw_df, raw_df.head(5)], ignore_index=True)
    assert len(clean(doubled)) == len(clean(raw_df))


def test_clean_rejects_missing_columns(raw_df):
    with pytest.raises(ValueError, match="missing columns"):
        clean(raw_df.drop(columns="age"))


def test_split_xy(clean_df):
    X, y = split_xy(clean_df)
    assert list(X.columns) == config.FEATURES
    assert len(X) == len(y)
