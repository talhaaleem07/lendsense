"""Tests for stateless data cleaning and deterministic splitting in src.data."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import (
    DAYS_EMPLOYED_SENTINEL,
    DEFAULT_RAW_PATH,
    clean,
    count_rule_impacts,
    load_raw,
    make_split,
    verify_split_matches_day2,
)


def _make_synthetic_df(n_rows: int = 100) -> pd.DataFrame:
    """Create a small deterministic synthetic DataFrame resembling application_train."""
    rng = np.random.default_rng(42)
    targets = np.array([1] * (n_rows // 10) + [0] * (n_rows - n_rows // 10))
    rng.shuffle(targets)

    days_birth = -rng.integers(8000, 24000, size=n_rows)
    days_employed = -rng.integers(100, 4000, size=n_rows)
    days_employed[:5] = DAYS_EMPLOYED_SENTINEL

    code_gender = np.array(["F" if i % 2 == 0 else "M" for i in range(n_rows)], dtype=object)
    code_gender[1] = "XNA"

    org_type = np.array(["Business Entity" if i % 3 else "School" for i in range(n_rows)], dtype=object)
    org_type[:5] = "XNA"

    own_car_age = np.full(n_rows, np.nan)
    own_car_age[0] = 5.0
    own_car_age[2] = 95.0  # Impossible relative to any applicant age < 66 yrs
    own_car_age[3] = -2.0  # Negative car age

    return pd.DataFrame({
        "SK_ID_CURR": np.arange(1, n_rows + 1),
        "TARGET": targets,
        "CODE_GENDER": pd.Series(code_gender, dtype="str"),
        "ORGANIZATION_TYPE": pd.Series(org_type, dtype="str"),
        "DAYS_BIRTH": days_birth,
        "DAYS_EMPLOYED": days_employed,
        "OWN_CAR_AGE": own_car_age,
        "AMT_INCOME_TOTAL": rng.uniform(50_000, 300_000, size=n_rows),
        "AMT_CREDIT": rng.uniform(100_000, 900_000, size=n_rows),
        "AMT_ANNUITY": rng.uniform(5_000, 40_000, size=n_rows),
        "AMT_GOODS_PRICE": rng.uniform(90_000, 850_000, size=n_rows),
        "EXT_SOURCE_2": rng.uniform(0.05, 0.85, size=n_rows),
    })


def test_clean_replaces_sentinel_and_adds_indicator():
    raw = _make_synthetic_df(20)
    cleaned = clean(raw)

    assert "DAYS_EMPLOYED_ANOM" in cleaned.columns
    assert int((cleaned["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).sum()) == 0
    assert cleaned["DAYS_EMPLOYED"].iloc[:5].isna().all()
    assert cleaned["DAYS_EMPLOYED_ANOM"].iloc[:5].tolist() == [1, 1, 1, 1, 1]
    assert cleaned["DAYS_EMPLOYED_ANOM"].iloc[5:].tolist() == [0] * 15
    assert (cleaned["DAYS_EMPLOYED"].iloc[5:] == raw["DAYS_EMPLOYED"].iloc[5:]).all()


def test_clean_preserves_shape_except_added_indicator():
    raw = _make_synthetic_df(40)
    cleaned = clean(raw)

    assert cleaned.shape == (raw.shape[0], raw.shape[1] + 1)
    assert set(cleaned.columns) == set(raw.columns) | {"DAYS_EMPLOYED_ANOM"}


def test_clean_replaces_code_gender_xna_and_keeps_org_xna():
    raw = _make_synthetic_df(20)
    cleaned = clean(raw)

    assert int((cleaned["CODE_GENDER"] == "XNA").sum()) == 0
    assert pd.isna(cleaned["CODE_GENDER"].iloc[1])
    assert int((cleaned["ORGANIZATION_TYPE"] == "XNA").sum()) == 5


def test_clean_replaces_impossible_car_age_and_domain_bounds():
    raw = _make_synthetic_df(20)
    raw.loc[6, "AMT_INCOME_TOTAL"] = 0.0
    raw.loc[7, "EXT_SOURCE_2"] = 1.25
    raw.loc[8, "DAYS_BIRTH"] = 100

    cleaned = clean(raw)
    assert cleaned["OWN_CAR_AGE"].iloc[0] == 5.0
    assert pd.isna(cleaned["OWN_CAR_AGE"].iloc[2])
    assert pd.isna(cleaned["OWN_CAR_AGE"].iloc[3])
    assert pd.isna(cleaned["AMT_INCOME_TOTAL"].iloc[6])
    assert pd.isna(cleaned["EXT_SOURCE_2"].iloc[7])
    assert pd.isna(cleaned["DAYS_BIRTH"].iloc[8])


def test_clean_is_idempotent_and_non_mutating():
    raw = _make_synthetic_df(30)
    raw_copy = raw.copy(deep=True)

    once = clean(raw)
    twice = clean(once)

    pd.testing.assert_frame_equal(raw, raw_copy)
    pd.testing.assert_frame_equal(once, twice)
    assert int(twice["DAYS_EMPLOYED_ANOM"].sum()) == 5


def test_count_rule_impacts_matches_synthetic_injections():
    raw = _make_synthetic_df(20)
    counts = count_rule_impacts(raw)

    assert counts["days_employed_sentinel"] == 5
    assert counts["code_gender_xna"] == 1
    assert counts["own_car_age_impossible"] == 2


def test_make_split_is_stratified_reproducible_and_matches_day2():
    raw = _make_synthetic_df(200)
    cleaned = clean(raw)

    train_1, test_1 = make_split(cleaned)
    train_2, test_2 = make_split(cleaned)

    assert len(train_1) == 170
    assert len(test_1) == 30
    assert set(train_1["SK_ID_CURR"]).isdisjoint(set(test_1["SK_ID_CURR"]))
    assert set(train_1["SK_ID_CURR"]) | set(test_1["SK_ID_CURR"]) == set(cleaned["SK_ID_CURR"])
    assert abs(train_1["TARGET"].mean() - cleaned["TARGET"].mean()) < 1e-6
    assert abs(test_1["TARGET"].mean() - cleaned["TARGET"].mean()) < 1e-6

    pd.testing.assert_frame_equal(train_1, train_2)
    pd.testing.assert_frame_equal(test_1, test_2)
    assert verify_split_matches_day2(raw[["SK_ID_CURR", "TARGET"]], train_1, test_1) is True


def test_load_raw_falls_back_to_serial_reader_on_memory_error(tmp_path: Path, monkeypatch):
    csv_file = tmp_path / "mini.csv"
    df_in = pd.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [0, 1]})
    df_in.to_csv(csv_file, index=False)

    real_read_csv = pd.read_csv

    def flaky_read_csv(filepath_or_buffer, *args, **kwargs):
        if isinstance(filepath_or_buffer, (str, Path)):
            raise MemoryError("simulated parallel reader OOM")
        return real_read_csv(filepath_or_buffer, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", flaky_read_csv)
    loaded = load_raw(csv_file)
    pd.testing.assert_frame_equal(loaded, df_in)


@pytest.mark.skipif(not DEFAULT_RAW_PATH.exists(), reason="data/application_train.csv not found")
def test_real_application_train_clean_and_split_invariants():
    raw_df = load_raw(DEFAULT_RAW_PATH)
    assert raw_df.shape == (307511, 122)

    raw_keys = raw_df[["SK_ID_CURR", "TARGET"]].copy()
    full_rate = float(raw_df["TARGET"].mean())

    cleaned_df = clean(raw_df, log_counts=False)
    del raw_df
    gc.collect()

    assert cleaned_df.shape == (307511, 123)
    assert int((cleaned_df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).sum()) == 0
    assert int((cleaned_df["CODE_GENDER"] == "XNA").sum()) == 0
    assert int((cleaned_df["ORGANIZATION_TYPE"] == "XNA").sum()) > 0

    train_df, test_df = make_split(cleaned_df)
    del cleaned_df
    gc.collect()

    assert train_df.shape == (261384, 123)
    assert test_df.shape == (46127, 123)
    assert verify_split_matches_day2(raw_keys, train_df, test_df) is True
    assert abs(float(train_df["TARGET"].mean()) - full_rate) < 0.0001
    assert abs(float(test_df["TARGET"].mean()) - full_rate) < 0.0001
    assert int(train_df["DAYS_EMPLOYED_ANOM"].sum()) == 46882
