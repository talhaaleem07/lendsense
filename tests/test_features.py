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
    build_cc_features,
    build_feature_table,
    build_installments_features,
    build_pos_features,
    build_previous_features,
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


def test_chunked_equals_single_pass_for_all_day6_builders_and_guards(tmp_path):
    # Previous application: applicant 200 spans chunk boundary; includes 365243 and 0 AMT_APPLICATION
    pa_df = pd.DataFrame({
        "SK_ID_CURR": [200, 200, 200, 201, 201],
        "NAME_CONTRACT_TYPE": ["Cash loans", "Consumer loans", "XNA", "Cash loans", "Cash loans"],
        "AMT_APPLICATION": [100_000.0, 50_000.0, 0.0, 80_000.0, 40_000.0],
        "AMT_CREDIT": [90_000.0, 60_000.0, 10_000.0, 80_000.0, 0.0],
        "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Unused offer", "Canceled", "Approved"],
        "DAYS_DECISION": [-100, -400, -500, -50, -200],
        "CNT_PAYMENT": [12.0, 24.0, np.nan, 10.0, 18.0],
        "DAYS_FIRST_DRAWING": [365243.0, -300.0, 365243.0, 365243.0, -180.0],
        "DAYS_FIRST_DUE": [-70.0, 365243.0, 365243.0, 365243.0, -150.0],
        "DAYS_LAST_DUE_1ST_VERSION": [290.0, 365243.0, 365243.0, 365243.0, 360.0],
        "DAYS_LAST_DUE": [365243.0, 365243.0, 365243.0, 365243.0, -10.0],
        "DAYS_TERMINATION": [365243.0, -200.0, 365243.0, 365243.0, -5.0],
    })
    pa_csv = tmp_path / "previous_application.csv"
    pa_df.to_csv(pa_csv, index=False)

    pa_full = build_previous_features(pa_csv, chunksize=100)
    pa_chunk = build_previous_features(pa_csv, chunksize=2)
    pd.testing.assert_frame_equal(pa_full, pa_chunk)

    row_200 = pa_chunk.set_index("SK_ID_CURR").loc[200]
    assert int(row_200["PA_N_APPS"]) == 3
    assert int(row_200["PA_N_APPROVED"]) == 1
    assert int(row_200["PA_N_REFUSED"]) == 1
    assert int(row_200["PA_N_CANCELED"]) == 0
    assert int(row_200["PA_N_UNUSED"]) == 1
    assert int(row_200["PA_DISTINCT_CONTRACT_TYPES"]) == 3
    assert np.isclose(row_200["PA_REFUSED_RATIO"], 1.0 / 3.0, rtol=1e-5)
    assert np.isclose(row_200["PA_DAYS_FIRST_DUE_MEAN"], -70.0)
    assert np.isclose(row_200["PA_DAYS_TERMINATION_MAX"], -200.0)
    assert not np.isinf(row_200["PA_CREDIT_TO_APP_MEAN"])

    # Installments: applicant 200 spans chunks; includes late, underpaid, early, 0-billed, and unpaid row
    ins_df = pd.DataFrame({
        "SK_ID_CURR": [200, 200, 200, 201, 201],
        "DAYS_INSTALMENT": [-100.0, -50.0, -20.0, -400.0, -10.0],
        "DAYS_ENTRY_PAYMENT": [-95.0, -60.0, np.nan, -400.0, -10.0],
        "AMT_INSTALMENT": [1000.0, 1000.0, 500.0, 0.0, 200.0],
        "AMT_PAYMENT": [800.0, 1000.0, np.nan, 100.0, 200.0],
    })
    ins_csv = tmp_path / "installments_payments.csv"
    ins_df.to_csv(ins_csv, index=False)

    ins_full = build_installments_features(ins_csv, chunksize=100)
    ins_chunk = build_installments_features(ins_csv, chunksize=2)
    pd.testing.assert_frame_equal(ins_full, ins_chunk)

    ins_200 = ins_chunk.set_index("SK_ID_CURR").loc[200]
    # 3 total records, 1 unpaid (counted separately), 2 paid: DPD = [5, 0], DBD = [0, 10]
    assert int(ins_200["INS_N_RECORDS"]) == 3
    assert int(ins_200["INS_N_UNPAID"]) == 1
    assert np.isclose(ins_200["INS_DPD_MEAN"], 2.5)
    assert np.isclose(ins_200["INS_DPD_MAX"], 5.0)
    assert np.isclose(ins_200["INS_DBD_MEAN"], 5.0)
    assert np.isclose(ins_200["INS_SHARE_LATE"], 0.5)
    assert np.isclose(ins_200["INS_SHARE_UNDERPAID"], 0.5)
    assert np.isclose(ins_200["INS_UNDERPAID_AMT_TOTAL"], 200.0)
    ins_201 = ins_chunk.set_index("SK_ID_CURR").loc[201]
    assert np.isclose(ins_201["INS_PAYMENT_RATIO_MEAN"], 1.0)  # 0-billed row guarded to NaN, not inf

    # POS_CASH: applicant 200 & loan 900 span chunk boundaries
    pos_df = pd.DataFrame({
        "SK_ID_PREV": [900, 900, 901, 902, 902],
        "SK_ID_CURR": [200, 200, 200, 201, 201],
        "MONTHS_BALANCE": [-15, -5, -2, -10, -1],
        "CNT_INSTALMENT_FUTURE": [6.0, 4.0, 2.0, 1.0, 0.0],
        "NAME_CONTRACT_STATUS": ["Active", "Active", "Completed", "Active", "Completed"],
        "SK_DPD": [0, 5, 0, 0, 2],
        "SK_DPD_DEF": [0, 0, 0, 0, 2],
    })
    pos_csv = tmp_path / "POS_CASH_balance.csv"
    pos_df.to_csv(pos_csv, index=False)

    pos_full = build_pos_features(pos_csv, chunksize=100)
    pos_chunk = build_pos_features(pos_csv, chunksize=2)
    pd.testing.assert_frame_equal(pos_full, pos_chunk)

    pos_200 = pos_chunk.set_index("SK_ID_CURR").loc[200]
    assert int(pos_200["POS_N_RECORDS"]) == 3
    assert int(pos_200["POS_N_LOANS"]) == 2
    assert np.isclose(pos_200["POS_SHARE_ACTIVE"], 2.0 / 3.0, rtol=1e-5)
    assert np.isclose(pos_200["POS_SHARE_DPD_12M"], 0.5)

    # Credit card: applicant 200 spans chunks; includes 0 limit, 0 drawings, 0 min_reg
    cc_df = pd.DataFrame({
        "SK_ID_CURR": [200, 200, 201, 201],
        "MONTHS_BALANCE": [-14, -3, -2, -1],
        "AMT_BALANCE": [500.0, 1000.0, 100.0, 0.0],
        "AMT_CREDIT_LIMIT_ACTUAL": [1000.0, 2000.0, 0.0, 1000.0],
        "AMT_DRAWINGS_ATM_CURRENT": [100.0, 0.0, 50.0, 0.0],
        "AMT_DRAWINGS_CURRENT": [200.0, 0.0, 100.0, 0.0],
        "AMT_INST_MIN_REGULARITY": [100.0, 0.0, 50.0, 50.0],
        "AMT_PAYMENT_TOTAL_CURRENT": [150.0, 200.0, 50.0, 100.0],
        "CNT_DRAWINGS_ATM_CURRENT": [1.0, 0.0, 1.0, 0.0],
        "SK_DPD": [0, 3, 0, 0],
    })
    cc_csv = tmp_path / "credit_card_balance.csv"
    cc_df.to_csv(cc_csv, index=False)

    cc_full = build_cc_features(cc_csv, chunksize=100)
    cc_chunk = build_cc_features(cc_csv, chunksize=2)
    pd.testing.assert_frame_equal(cc_full, cc_chunk)

    cc_201 = cc_chunk.set_index("SK_ID_CURR").loc[201]
    assert np.isclose(cc_201["CC_UTILIZATION_MEAN"], 0.0)
    assert not np.isinf(cc_201["CC_UTILIZATION_MAX"])


def test_build_feature_table_preserves_order_and_matches_train_test_schema(tmp_path):
    # Minimal bureau fixture matching schema
    bu_df = pd.DataFrame({
        "SK_ID_CURR": [200],
        "BU_BUREAU_LOANS": [2],
        "BU_DEBT_TO_CREDIT": [0.4],
    })
    pa_df = pd.DataFrame({"SK_ID_CURR": [200], "PA_N_APPS": [3], "PA_REFUSED_RATIO": [0.33]})
    ins_df = pd.DataFrame({"SK_ID_CURR": [200], "INS_N_RECORDS": [5], "INS_N_UNPAID": [0], "INS_N_RECORDS_365D": [2], "INS_DPD_MEAN": [1.2]})
    pos_df = pd.DataFrame({"SK_ID_CURR": [200], "POS_N_RECORDS": [4], "POS_N_LOANS": [1], "POS_SK_DPD_MEAN": [0.0]})
    cc_df = pd.DataFrame({"SK_ID_CURR": [200], "CC_N_RECORDS": [2], "CC_UTILIZATION_MEAN": [0.25]})

    train_syn = _make_sample_df(4)
    train_syn["SK_ID_CURR"] = [202, 200, 203, 204]
    train_syn.index = pd.Index([10, 20, 30, 40])

    test_syn = _make_sample_df(2)
    test_syn["SK_ID_CURR"] = [205, 200]
    test_syn.index = pd.Index([5, 6])

    ft_train = build_feature_table(
        train_syn,
        bureau_features=bu_df,
        previous_features=pa_df,
        installments_features=ins_df,
        pos_features=pos_df,
        cc_features=cc_df,
    )
    ft_test = build_feature_table(
        test_syn,
        bureau_features=bu_df,
        previous_features=pa_df,
        installments_features=ins_df,
        pos_features=pos_df,
        cc_features=cc_df,
    )

    assert len(ft_train) == 4
    assert ft_train.index.equals(train_syn.index)
    assert ft_train["SK_ID_CURR"].tolist() == [202, 200, 203, 204]
    assert list(ft_train.columns) == list(ft_test.columns)
    assert ft_train.dtypes.to_dict() == ft_test.dtypes.to_dict()

    for ind in ("BU_HAS_BUREAU", "HAS_PA", "HAS_INS", "HAS_POS", "HAS_CC"):
        assert int(ft_train.loc[20, ind]) == 1
        assert int(ft_train.loc[10, ind]) == 0

    assert int(ft_train.loc[10, "PA_N_APPS"]) == 0
    assert np.isnan(ft_train.loc[10, "PA_REFUSED_RATIO"])
    assert np.isnan(ft_train.loc[10, "CC_UTILIZATION_MEAN"])
