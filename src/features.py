"""Stateless feature engineering and feature-matrix extraction for LendSense.

Day 4 provides row-wise domain ratio features and the canonical DROP_COLS
fairness/identifier exclusion list. Auxiliary-table aggregations (bureau,
previous_application, etc.) will be appended in Day 5-6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Protected/sensitive attributes, proxy columns, identifiers, and label dropped
# before model training. Retained in the cleaned parquet files strictly for
# post-training Day 12 fairness auditing.
DROP_COLS: tuple[str, ...] = (
    "TARGET",
    "SK_ID_CURR",
    "CODE_GENDER",
    "DAYS_BIRTH",
    "NAME_FAMILY_STATUS",
    "NAME_EDUCATION_TYPE",
    "CNT_CHILDREN",
)

RATIO_COLS: tuple[str, ...] = (
    "CREDIT_INCOME",
    "ANNUITY_INCOME",
    "TERM",
)


# ---------------------------------------------------------------------------
# Row-wise Ratio Features (Stateless, Day 4)
# ---------------------------------------------------------------------------


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide numerator by denominator element-wise, converting zero/inf to NaN."""
    num = numerator.to_numpy(dtype=np.float64, copy=False)
    den = denominator.to_numpy(dtype=np.float64, copy=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        valid_input = np.isfinite(num) & np.isfinite(den) & (den != 0.0)
        ratio = np.where(valid_input, num / den, np.nan)
    ratio_f32 = ratio.astype(np.float32)
    ratio_f32 = np.where(np.isfinite(ratio_f32), ratio_f32, np.float32(np.nan))
    return pd.Series(ratio_f32, index=numerator.index, dtype=np.float32)


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with row-wise underwriting ratio features appended.

    Added columns (stateless arithmetic, safe across CV folds):
    - CREDIT_INCOME  = AMT_CREDIT / AMT_INCOME_TOTAL
    - ANNUITY_INCOME = AMT_ANNUITY / AMT_INCOME_TOTAL
    - TERM           = AMT_CREDIT / AMT_ANNUITY

    Note: EMPLOYED_RATIO (DAYS_EMPLOYED / DAYS_BIRTH) is intentionally omitted
    because DAYS_BIRTH is excluded as a protected/fairness attribute in DROP_COLS.
    """
    out = df.copy()
    out["CREDIT_INCOME"] = _safe_divide(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
    out["ANNUITY_INCOME"] = _safe_divide(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
    out["TERM"] = _safe_divide(out["AMT_CREDIT"], out["AMT_ANNUITY"])
    return out


# ---------------------------------------------------------------------------
# Feature Matrix Extraction & Memory Helpers
# ---------------------------------------------------------------------------


def downcast_floats(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with float64 columns downcast to float32 to halve RAM usage."""
    out = df.copy()
    float64_cols = out.select_dtypes(include=["float64"]).columns
    for col in float64_cols:
        out[col] = out[col].astype(np.float32)
    return out


def get_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Apply stateless ratio engineering, exclude DROP_COLS, and return (X, y)."""
    if "TARGET" not in df.columns:
        raise KeyError("Expected 'TARGET' column in dataframe passed to get_X_y().")

    featured = add_ratios(df)
    y = featured["TARGET"].astype(np.int64).copy()
    cols_to_drop = [col for col in DROP_COLS if col in featured.columns]
    X = featured.drop(columns=cols_to_drop)
    return X, y


# ---------------------------------------------------------------------------
# Auxiliary Table Aggregations (Reserved for Day 5-6)
# ---------------------------------------------------------------------------
