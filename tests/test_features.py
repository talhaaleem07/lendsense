"""Unit tests for stateless ratio features and leakage-safe pipeline helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.baseline import build_pipeline, make_cv_folds, run_sanity_checks, split_feature_types
from src.features import DROP_COLS, RATIO_COLS, add_ratios, get_X_y


def _make_sample_df(n_rows: int = 30) -> pd.DataFrame:
    """Create a small deterministic synthetic DataFrame for feature and pipeline tests."""
    rng = np.random.default_rng(42)
    targets = np.array([1 if i % 5 == 0 else 0 for i in range(n_rows)], dtype=np.int64)
    return pd.DataFrame({
        "SK_ID_CURR": np.arange(100, 100 + n_rows),
        "TARGET": targets,
        "CODE_GENDER": pd.Series(["F" if i % 2 == 0 else "M" for i in range(n_rows)], dtype="str"),
        "DAYS_BIRTH": -rng.integers(8000, 22000, size=n_rows),
        "NAME_FAMILY_STATUS": pd.Series(["Married" if i % 3 else "Single" for i in range(n_rows)], dtype="str"),
        "NAME_EDUCATION_TYPE": pd.Series(["Higher education" if i % 2 else "Secondary" for i in range(n_rows)], dtype="str"),
        "CNT_CHILDREN": rng.integers(0, 4, size=n_rows),
        "AMT_INCOME_TOTAL": rng.uniform(40_000.0, 250_000.0, size=n_rows),
        "AMT_CREDIT": rng.uniform(80_000.0, 800_000.0, size=n_rows),
        "AMT_ANNUITY": rng.uniform(4_000.0, 35_000.0, size=n_rows),
        "EXT_SOURCE_2": rng.uniform(0.1, 0.9, size=n_rows),
        "OCCUPATION_TYPE": pd.Series(["Laborers" if i % 2 else None for i in range(n_rows)], dtype="str"),
    })


def test_add_ratios_adds_three_cols_and_does_not_mutate_input():
    df = _make_sample_df(12)
    df_orig = df.copy(deep=True)

    out = add_ratios(df)

    pd.testing.assert_frame_equal(df, df_orig)
    assert out.shape == (df.shape[0], df.shape[1] + 3)
    assert set(out.columns) == set(df.columns) | set(RATIO_COLS)
    assert "EMPLOYED_RATIO" not in out.columns


def test_add_ratios_handles_zero_and_nan_denominators_without_inf():
    df = _make_sample_df(6)
    df.loc[0, "AMT_INCOME_TOTAL"] = 0.0
    df.loc[1, "AMT_ANNUITY"] = 0.0
    df.loc[2, "AMT_ANNUITY"] = np.nan
    df.loc[3, "AMT_CREDIT"] = np.inf

    out = add_ratios(df)

    for col in RATIO_COLS:
        assert int(np.isinf(out[col].to_numpy()).sum()) == 0

    assert np.isnan(out.loc[0, "CREDIT_INCOME"])
    assert np.isnan(out.loc[0, "ANNUITY_INCOME"])
    assert np.isnan(out.loc[1, "TERM"])
    assert np.isnan(out.loc[2, "TERM"])
    assert np.isnan(out.loc[3, "CREDIT_INCOME"])
    assert np.isnan(out.loc[3, "TERM"])

    # Valid row matches exact arithmetic ratio
    expected_term = np.float32(df.loc[4, "AMT_CREDIT"] / df.loc[4, "AMT_ANNUITY"])
    assert np.isclose(out.loc[4, "TERM"], expected_term, rtol=1e-5)


def test_get_X_y_excludes_drop_cols_and_target():
    df = _make_sample_df(20)
    X, y = get_X_y(df)

    for forbidden in DROP_COLS:
        assert forbidden not in X.columns
    assert "TARGET" not in X.columns
    assert y.equals(df["TARGET"])
    assert set(RATIO_COLS).issubset(set(X.columns))

    sanity = run_sanity_checks(X, y)
    assert sanity["drop_cols_verified_absent"] is True


def test_baseline_pipeline_and_folds_on_synthetic_data():
    df = _make_sample_df(40)
    X, y = get_X_y(df)
    num_cols, cat_cols = split_feature_types(X)

    folds_a = make_cv_folds(X, y, n_splits=5, seed=42)
    folds_b = make_cv_folds(X, y, n_splits=5, seed=42)
    assert np.array_equal(folds_a, folds_b)
    assert set(folds_a.tolist()) == {0, 1, 2, 3, 4}

    pipe = build_pipeline(num_cols, cat_cols, C=0.1, min_frequency=2)
    pipe.fit(X.iloc[folds_a != 0], y.iloc[folds_a != 0])
    preds = pipe.predict_proba(X.iloc[folds_a == 0])[:, 1]
    assert preds.shape == (int((folds_a == 0).sum()),)
    assert np.all((preds >= 0.0) & (preds <= 1.0))
