"""Unit tests for stateless ratio features and leakage-safe pipeline helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.baseline import build_pipeline, make_cv_folds, run_sanity_checks, split_feature_types
from src.features import (
    DROP_COLS,
    RATIO_COLS,
    add_bureau_features,
    add_ratios,
    build_bureau_balance_agg,
    build_bureau_features,
    get_X_y,
)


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


def test_build_bureau_balance_agg_chunked_equals_single_pass(tmp_path):
    # Loan 102 spans chunk boundary (rows 2 & 3 with chunksize=3)
    bb_rows = pd.DataFrame({
        "SK_ID_BUREAU": [101, 101, 102, 102, 102, 103, 103],
        "MONTHS_BALANCE": [-2, -1, -3, -2, -1, -2, -1],
        "STATUS": ["0", "C", "X", "2", "5", "0", "1"],
    })
    bb_csv = tmp_path / "bureau_balance.csv"
    bb_rows.to_csv(bb_csv, index=False)

    full_pass = build_bureau_balance_agg(bb_csv, chunksize=100)
    chunked_pass = build_bureau_balance_agg(bb_csv, chunksize=3)

    pd.testing.assert_frame_equal(full_pass, chunked_pass)

    # Loan 101: '0' and 'C' -> non-delinquent
    assert int(chunked_pass.loc[101, "months_count"]) == 2
    assert int(chunked_pass.loc[101, "months_dpd"]) == 0
    assert np.isclose(chunked_pass.loc[101, "share_dpd"], 0.0)
    assert int(chunked_pass.loc[101, "worst_status"]) == 0

    # Loan 102 split across chunks: 'X' (0), '2' (2), '5' (5) -> 2 of 3 months DPD, worst 5
    assert int(chunked_pass.loc[102, "months_count"]) == 3
    assert int(chunked_pass.loc[102, "months_dpd"]) == 2
    assert np.isclose(chunked_pass.loc[102, "share_dpd"], 2.0 / 3.0, rtol=1e-5)
    assert int(chunked_pass.loc[102, "worst_status"]) == 5


def test_add_bureau_features_preserves_order_handles_no_bureau_and_zero_div(tmp_path):
    # Applicant 100 has 3 bureau loans; applicant 101 has 1 loan with 0 credit sum; applicant 102 has none
    bureau_rows = pd.DataFrame({
        "SK_ID_CURR": [100, 100, 100, 101],
        "SK_ID_BUREAU": [101, 102, 103, 104],
        "CREDIT_ACTIVE": ["Active", "Closed", "Sold", "Active"],
        "DAYS_CREDIT": [-100, -500, -900, -50],
        "CREDIT_DAY_OVERDUE": [0, 10, 0, 0],
        "DAYS_CREDIT_ENDDATE": [200.0, -200.0, -400.0, 100.0],
        "AMT_CREDIT_MAX_OVERDUE": [0.0, 500.0, 100.0, np.nan],
        "CNT_CREDIT_PROLONG": [0, 1, 0, 0],
        "AMT_CREDIT_SUM": [100_000.0, 50_000.0, 20_000.0, 0.0],
        "AMT_CREDIT_SUM_DEBT": [40_000.0, 0.0, 10_000.0, 5_000.0],
        "AMT_CREDIT_SUM_LIMIT": [10_000.0, 0.0, 0.0, 0.0],
        "AMT_CREDIT_SUM_OVERDUE": [0.0, 50.0, 0.0, 0.0],
        "CREDIT_TYPE": ["Consumer credit", "Credit card", "Microloan", "Consumer credit"],
        "DAYS_CREDIT_UPDATE": [-5, -100, -300, -2],
    })
    b_csv = tmp_path / "bureau.csv"
    bureau_rows.to_csv(b_csv, index=False)

    bb_rows = pd.DataFrame({
        "SK_ID_BUREAU": [101, 102, 102],
        "MONTHS_BALANCE": [-1, -2, -1],
        "STATUS": ["0", "1", "C"],
    })
    bb_csv = tmp_path / "bureau_balance.csv"
    bb_rows.to_csv(bb_csv, index=False)

    bb_agg = build_bureau_balance_agg(bb_csv, chunksize=2)
    b_feats = build_bureau_features(b_csv, bb_agg)

    # Non-sequential custom index & out-of-order SK_ID_CURR including thin-file applicant 102
    app_df = _make_sample_df(3)
    app_df["SK_ID_CURR"] = [102, 100, 101]
    app_df.index = pd.Index([30, 10, 20])

    merged = add_bureau_features(app_df, b_feats)

    assert len(merged) == 3
    assert merged.index.equals(app_df.index)
    assert merged["SK_ID_CURR"].tolist() == [102, 100, 101]

    # Applicant 102 (no bureau history) -> BU_HAS_BUREAU = 0, counts = 0, continuous = NaN
    assert int(merged.loc[30, "BU_HAS_BUREAU"]) == 0
    assert int(merged.loc[30, "BU_BUREAU_LOANS"]) == 0
    assert np.isnan(merged.loc[30, "BU_DEBT_TO_CREDIT"])
    assert np.isnan(merged.loc[30, "BU_DAYS_CREDIT_RECENT"])

    # Applicant 100 (3 bureau loans) -> aggregated accurately without duplicating rows
    assert int(merged.loc[10, "BU_HAS_BUREAU"]) == 1
    assert int(merged.loc[10, "BU_BUREAU_LOANS"]) == 3
    assert int(merged.loc[10, "BU_N_ACTIVE"]) == 1
    assert int(merged.loc[10, "BU_N_CLOSED"]) == 1
    assert int(merged.loc[10, "BU_N_BAD_DEBT_OR_SOLD"]) == 1
    assert int(merged.loc[10, "BU_DISTINCT_CREDIT_TYPES"]) == 3
    assert int(merged.loc[10, "BU_N_MICROLOANS"]) == 1
    assert np.isclose(merged.loc[10, "BU_DEBT_TO_CREDIT"], 50_000.0 / 170_000.0, rtol=1e-5)

    # Applicant 101 (zero credit sum) -> guarded NaN, never inf
    assert int(merged.loc[20, "BU_HAS_BUREAU"]) == 1
    assert np.isnan(merged.loc[20, "BU_DEBT_TO_CREDIT"])
    assert not np.isinf(merged.loc[20, "BU_DEBT_TO_CREDIT"])

    # Verify get_X_y integration with bureau_features preserves DROP_COLS exclusion
    X, y = get_X_y(app_df, bureau_features=b_feats)
    for forbidden in DROP_COLS:
        assert forbidden not in X.columns
    assert "BU_HAS_BUREAU" in X.columns
    assert len(X) == len(y) == 3
