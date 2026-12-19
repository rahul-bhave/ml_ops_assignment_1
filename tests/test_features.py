import numpy as np

from src import config
from src.data import split_xy
from src.features import build_preprocessor


def test_preprocessor_output_has_no_nan_and_expected_width(clean_df):
    X, _ = split_xy(clean_df)
    out = build_preprocessor().fit_transform(X)
    n_onehot = sum(len(v) for v in config.CATEGORY_LEVELS.values())
    assert out.shape == (len(X), len(config.NUMERIC_FEATURES) + n_onehot + len(config.BINARY_FEATURES))
    assert not np.isnan(out).any()


def test_numeric_features_are_standardised(clean_df):
    X, _ = split_xy(clean_df)
    out = build_preprocessor().fit_transform(X)
    numeric = out[:, : len(config.NUMERIC_FEATURES)]
    assert np.allclose(numeric.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(numeric.std(axis=0), 1, atol=1e-8)


def test_unknown_category_does_not_crash(clean_df):
    X, _ = split_xy(clean_df)
    pre = build_preprocessor().fit(X)
    odd = X.head(1).copy()
    odd["thal"] = 99.0
    out = pre.transform(odd)
    names = list(pre.get_feature_names_out())
    thal_columns = [i for i, n in enumerate(names) if n.startswith("thal_")]
    assert out[0, thal_columns].sum() == 0


def test_feature_names_are_stable(clean_df):
    X, _ = split_xy(clean_df)
    a = build_preprocessor().fit(X.sample(100, random_state=1)).get_feature_names_out()
    b = build_preprocessor().fit(X.sample(100, random_state=2)).get_feature_names_out()
    assert list(a) == list(b)
