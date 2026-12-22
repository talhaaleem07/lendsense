"""Lightweight inference-only runtime helpers for the LendSense agent.

Provides the exact inference subset of policy scoring, categorical encoding,
column boundary guards, and TreeSHAP log-odds explanation without importing
training/plotting dependencies (`torch`, `mlflow`, `matplotlib`, `pyarrow`,
`optuna`). The canonical Phase 1-2 training/analysis modules (`src/policy.py`,
`src/xgb_cv.py`, `src/final_model.py`, `src/explain.py`) remain untouched.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features import DROP_COLS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FINAL_META_PATH = PROJECT_ROOT / "models" / "final_model_meta.json"
DEFAULT_XGB_FINAL_PATH = PROJECT_ROOT / "models" / "xgb_final.json"
DEFAULT_CATEGORIES_OUT_PATH = PROJECT_ROOT / "models" / "categories.json"
DEFAULT_POLICY_THRESHOLDS_PATH = PROJECT_ROOT / "models" / "policy_thresholds.json"


def resolve_model_dir(model_dir: Path | str | None = None) -> Path:
    """Resolve the active model artifact directory (`MODEL_DIR` env or default `models/`)."""
    raw = os.getenv("MODEL_DIR", "").strip() if model_dir is None else str(model_dir).strip()
    if not raw:
        return (PROJECT_ROOT / "models").resolve()
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def get_model_artifact_path(filename: str, model_dir: Path | str | None = None) -> Path:
    """Return resolved path to an inference artifact inside `MODEL_DIR` (or `models/`)."""
    return (resolve_model_dir(model_dir) / filename).resolve()

ADDITIVITY_ATOL = 1e-4

FRIENDLY_FEATURE_NAMES: dict[str, str] = {
    "EXT_SOURCE_1": "External Risk Score 1",
    "EXT_SOURCE_2": "External Risk Score 2",
    "EXT_SOURCE_3": "External Risk Score 3",
    "CREDIT_INCOME": "Requested Credit / Annual Income Ratio",
    "ANNUITY_INCOME": "Annualized Payment / Income Ratio",
    "TERM": "Implied Loan Term (Credit / Annuity Months)",
    "AMT_CREDIT": "Requested Loan Amount",
    "AMT_ANNUITY": "Loan Monthly/Periodic Annuity",
    "AMT_GOODS_PRICE": "Financed Goods Price",
    "AMT_INCOME_TOTAL": "Declared Annual Income",
    "DAYS_EMPLOYED": "Employment Tenure (Days Before Application)",
    "DAYS_EMPLOYED_ANOM": "Pensioner / Unemployed Sentinel Flag",
    "DAYS_ID_PUBLISH": "Days Since ID Document Issued",
    "DAYS_REGISTRATION": "Days Since Registration Changed",
    "DAYS_LAST_PHONE_CHANGE": "Days Since Last Phone Change",
    "OWN_CAR_AGE": "Age of Applicant's Vehicle (Years)",
    "NAME_CONTRACT_TYPE": "Loan Contract Type (Cash vs. Revolving)",
    "OCCUPATION_TYPE": "Occupation Category",
    "ORGANIZATION_TYPE": "Employer Organization Sector",
    "NAME_INCOME_TYPE": "Primary Income Source",
    "FLAG_DOCUMENT_3": "Submitted Standard Document #3",
    "REGION_RATING_CLIENT_W_CITY": "Regional Socio-Economic Risk Rating (City)",
    "DEF_30_CNT_SOCIAL_CIRCLE": "30-Day Defaults in Social Circle",
    "BU_DEBT_TO_CREDIT": "Credit Bureau Active Debt / Credit Limit Ratio",
    "BU_ACTIVE_RATIO": "Share of Active Credit Bureau Accounts",
    "BU_DAYS_CREDIT_RECENT": "Most Recent Credit Bureau Application (Days)",
    "BU_DAYS_CREDIT_OLDEST": "Oldest Credit Bureau Account History (Days)",
    "BU_N_MICROLOANS": "Number of Prior Bureau Microloans",
    "BU_TOTAL_OVERDUE_AMT": "Total Overdue Amount Across Bureau Loans",
    "PA_REFUSED_RATIO": "Share of Refused Prior Applications",
    "PA_APPROVED_RATIO": "Share of Approved Prior Applications",
    "PA_CREDIT_TO_APP_MEAN": "Mean Approved Credit / Requested Ratio (Prior Apps)",
    "INS_DPD_MEAN_365D": "Mean Installment Days Past Due (Last 365 Days)",
    "INS_LATE_SHARE_365D": "Share of Late Installments (Last 365 Days)",
    "INS_SHARE_LATE": "Lifetime Share of Late Installments",
    "POS_SK_DPD_DEF_MEAN": "Mean Defaulted POS Days Past Due",
    "POS_SHARE_DPD_12M": "Share of Delinquent POS Months (Last 12 Months)",
    "CC_UTILIZATION_MEAN_12M": "Mean Credit Card Utilization (Last 12 Months)",
    "CC_UTILIZATION_MEAN": "Lifetime Mean Credit Card Utilization",
    "CC_UTILIZATION_MAX": "Peak Historical Credit Card Utilization",
    "CC_DRAWINGS_ATM_MEAN": "Mean Credit Card ATM Cash Drawings",
    "CC_ATM_SHARE_MEAN": "Share of Credit Card Drawings via ATM",
    "CC_BALANCE_MEAN": "Mean Revolving Credit Card Balance",
    "CC_PAY_MIN_RATIO_MEAN": "Mean Credit Card Payment / Minimum Due Ratio",
}


def get_friendly_name(feature_name: str) -> str:
    """Return human-readable label for a feature, falling back to column name."""
    return FRIENDLY_FEATURE_NAMES.get(feature_name, feature_name)


def verify_no_dropped_cols(X: pd.DataFrame) -> None:
    """Assert DROP_COLS and TARGET are strictly absent from feature matrix X."""
    leaked = [col for col in DROP_COLS if col in X.columns]
    if leaked:
        raise AssertionError(f"DROP_COLS leaked into model matrix: {leaked}")
    if "TARGET" in X.columns:
        raise AssertionError("TARGET leaked into model matrix.")


def load_categories(path: Path = DEFAULT_CATEGORIES_OUT_PATH) -> dict[str, list[str]]:
    """Load persisted categorical vocabularies from JSON."""
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return {str(k): [str(v) for v in vals] for k, vals in payload.items()}


def apply_categories(
    X: pd.DataFrame,
    categories_map: dict[str, list[str]],
    *,
    inplace: bool = False,
) -> pd.DataFrame:
    """Cast columns in categories_map to pandas 'category' dtype (unseen levels -> NaN)."""
    out = X if inplace else X.copy()
    for col, cats in categories_map.items():
        if col not in out.columns:
            raise KeyError(f"Expected categorical column {col!r} in DataFrame.")
        cats_list = list(cats)
        cat_dtype = pd.CategoricalDtype(categories=cats_list, ordered=False)
        s = out[col]
        if (
            isinstance(s.dtype, pd.CategoricalDtype)
            and list(s.cat.categories) == cats_list
            and not s.cat.ordered
        ):
            continue
        if pd.api.types.is_object_dtype(s.dtype):
            non_null = s.notna()
            if non_null.any() and not all(isinstance(v, str) for v in s[non_null]):
                s = s.where(s.isna(), s.astype(str))
        out[col] = s.where(s.isin(cats_list)).astype(cat_dtype)
    return out


def load_policy_thresholds(path: Path = DEFAULT_POLICY_THRESHOLDS_PATH) -> dict[str, Any]:
    """Load saved policy thresholds JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _extract_thresholds(thresholds: tuple[float, float] | dict[str, Any] | None) -> tuple[float, float]:
    """Resolve (t_low, t_high) from tuple, policy dict, or saved JSON."""
    if thresholds is None:
        payload = load_policy_thresholds(DEFAULT_POLICY_THRESHOLDS_PATH)
        return float(payload["t_low"]), float(payload["t_high"])
    if isinstance(thresholds, dict):
        return float(thresholds["t_low"]), float(thresholds["t_high"])
    if len(thresholds) != 2:
        raise ValueError(f"Expected (t_low, t_high), got {thresholds}")
    return float(thresholds[0]), float(thresholds[1])


def apply_policy(
    p_calibrated: float | np.ndarray | list[float] | pd.Series,
    thresholds: tuple[float, float] | dict[str, Any] | None = None,
) -> str | np.ndarray:
    """Map calibrated probability(s) to 'approve', 'review', or 'reject'."""
    t_low, t_high = _extract_thresholds(thresholds)
    if not (0.0 <= t_low <= t_high <= 1.0):
        raise ValueError(f"Invalid thresholds: t_low={t_low}, t_high={t_high}")

    if np.ndim(p_calibrated) == 0:
        val = float(p_calibrated)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite probability passed to apply_policy: {val}")
        if val < t_low:
            return "approve"
        if val < t_high:
            return "review"
        return "reject"

    p_arr = np.asarray(p_calibrated, dtype=np.float64)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("Non-finite probabilities passed to apply_policy().")

    decisions = np.full(p_arr.shape, "reject", dtype="<U7")
    decisions[p_arr < t_high] = "review"
    decisions[p_arr < t_low] = "approve"
    return decisions


def risk_band(
    p_calibrated: float | np.ndarray | list[float] | pd.Series,
    thresholds: tuple[float, float] | dict[str, Any] | None = None,
) -> str | np.ndarray:
    """Map calibrated probability(s) to 'low', 'medium', or 'high' risk bands."""
    t_low, t_high = _extract_thresholds(thresholds)
    if not (0.0 <= t_low <= t_high <= 1.0):
        raise ValueError(f"Invalid thresholds: t_low={t_low}, t_high={t_high}")

    if np.ndim(p_calibrated) == 0:
        val = float(p_calibrated)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite probability passed to risk_band: {val}")
        if val < t_low:
            return "low"
        if val < t_high:
            return "medium"
        return "high"

    p_arr = np.asarray(p_calibrated, dtype=np.float64)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("Non-finite probabilities passed to risk_band().")

    bands = np.full(p_arr.shape, "high", dtype="<U6")
    bands[p_arr < t_high] = "medium"
    bands[p_arr < t_low] = "low"
    return bands


def _as_booster(model: xgb.Booster | xgb.XGBClassifier) -> xgb.Booster:
    if isinstance(model, xgb.Booster):
        return model
    if hasattr(model, "get_booster"):
        return model.get_booster()
    raise TypeError(f"Expected xgb.Booster or xgb.XGBClassifier, got {type(model).__name__}")


def _to_python_scalar(val: Any) -> Any:
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)) or pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val)


def _align_row_for_model(row_df: pd.DataFrame, booster: xgb.Booster) -> pd.DataFrame:
    if len(row_df) != 1:
        raise ValueError(f"explain_applicant() expects exactly 1 row, got {len(row_df)}.")
    verify_no_dropped_cols(row_df)
    if booster.feature_names is not None:
        missing = [c for c in booster.feature_names if c not in row_df.columns]
        if missing:
            raise KeyError(f"row_df missing required model features: {missing[:10]}")
        return row_df[list(booster.feature_names)]
    return row_df


def explain_applicant(
    row_df: pd.DataFrame,
    model: xgb.Booster | xgb.XGBClassifier,
    *,
    top_k: int = 5,
    atol: float = ADDITIVITY_ATOL,
) -> list[dict[str, Any]]:
    """Return top_k signed raw log-odds feature contributions for a single applicant row."""
    booster = _as_booster(model)
    row_aligned = _align_row_for_model(row_df, booster)
    feat_names = list(row_aligned.columns)

    dm = xgb.DMatrix(row_aligned, enable_categorical=True)
    contribs_all = np.asarray(booster.predict(dm, pred_contribs=True), dtype=np.float64)
    margin = np.asarray(booster.predict(dm, output_margin=True), dtype=np.float64)

    if contribs_all.shape != (1, len(feat_names) + 1):
        raise AssertionError(f"Unexpected pred_contribs shape {contribs_all.shape}")

    sum_plus_bias = float(contribs_all[0].sum())
    raw_margin = float(margin[0])
    if abs(sum_plus_bias - raw_margin) > atol:
        raise AssertionError(
            f"SHAP additivity check failed: sum={sum_plus_bias:.8f} vs margin={raw_margin:.8f} (atol={atol})"
        )

    feat_contribs = contribs_all[0, :-1]
    order = np.argsort(-np.abs(feat_contribs), kind="mergesort")

    top_items: list[dict[str, Any]] = []
    for idx in order[:top_k]:
        col = feat_names[int(idx)]
        val = _to_python_scalar(row_aligned.iloc[0, int(idx)])
        contrib = float(feat_contribs[int(idx)])
        direction = "raises risk" if contrib > 0.0 else ("lowers risk" if contrib < 0.0 else "neutral")
        top_items.append({
            "feature": col,
            "friendly_name": get_friendly_name(col),
            "value": val,
            "contribution": contrib,
            "abs_contribution": float(abs(contrib)),
            "direction": direction,
        })
    return top_items
