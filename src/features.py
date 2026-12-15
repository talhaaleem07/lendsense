"""Stateless feature engineering and feature-matrix extraction for LendSense.

Day 4 provides row-wise domain ratio features and the canonical DROP_COLS
fairness/identifier exclusion list. Auxiliary-table aggregations (bureau,
previous_application, etc.) will be appended in Day 5-6.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import time
from pathlib import Path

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


def get_X_y(
    df: pd.DataFrame,
    bureau_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply optional bureau merge + stateless ratios, exclude DROP_COLS, and return (X, y)."""
    if "TARGET" not in df.columns:
        raise KeyError("Expected 'TARGET' column in dataframe passed to get_X_y().")

    working = add_bureau_features(df, bureau_features) if bureau_features is not None else df
    featured = add_ratios(working)
    y = featured["TARGET"].astype(np.int64).copy()
    cols_to_drop = [col for col in DROP_COLS if col in featured.columns]
    X = featured.drop(columns=cols_to_drop)
    return X, y


# ---------------------------------------------------------------------------
# Credit Bureau Aggregations (Stateless, Day 5)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUREAU_PATH = PROJECT_ROOT / "data" / "bureau.csv"
DEFAULT_BUREAU_BALANCE_PATH = PROJECT_ROOT / "data" / "bureau_balance.csv"
DEFAULT_BUREAU_OUT_PATH = PROJECT_ROOT / "data" / "bureau_features.parquet"

_DPD_STATUS_MAP: dict[str, int] = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}

_BUREAU_COUNT_COLS: tuple[str, ...] = (
    "BU_BUREAU_LOANS",
    "BU_N_ACTIVE",
    "BU_N_CLOSED",
    "BU_N_BAD_DEBT_OR_SOLD",
    "BU_N_OVERDUE_LOANS",
    "BU_PROLONGATIONS_TOTAL",
    "BU_DISTINCT_CREDIT_TYPES",
    "BU_N_MICROLOANS",
    "BU_BB_MONTHS_TOTAL",
)

# Column descriptions explaining underwriting utility for every BU_ feature:
# BU_BUREAU_LOANS       : Total prior external credit lines (credit history depth).
# BU_N_ACTIVE             : Currently open external loans competing for cash flow.
# BU_N_CLOSED             : Successfully retired external loans (proven repayment).
# BU_N_BAD_DEBT_OR_SOLD   : Charged-off, sold, or bad-debt bureau accounts (severe risk).
# BU_ACTIVE_RATIO         : Fraction of bureau lines still open vs. closed.
# BU_CREDIT_SUM_TOTAL     : Total external credit limit/principal extended historically.
# BU_CREDIT_SUM_MEAN      : Average ticket size of external loans (borrowing scale).
# BU_DEBT_TOTAL           : Total current outstanding balance across external lenders.
# BU_DEBT_TO_CREDIT       : Current debt-to-credit utilization across external bureau lines.
# BU_ACTIVE_DEBT_TOTAL    : Current outstanding debt specifically on active bureau loans.
# BU_CREDIT_LIMIT_TOTAL   : Total revolving/card credit limits reported at the bureau.
# BU_MAX_OVERDUE_DAYS     : Worst current days past due across any external bureau loan.
# BU_TOTAL_OVERDUE_AMT    : Total dollar amount currently overdue at external lenders.
# BU_MAX_OVERDUE_AMT      : Historical peak overdue amount ever recorded on external loans.
# BU_N_OVERDUE_LOANS      : Count of external loans currently in delinquency (>0 DPD).
# BU_PROLONGATIONS_TOTAL  : Total times external loans were prolonged/restructured.
# BU_DAYS_CREDIT_RECENT   : Recency (days) of most recent external credit inquiry/loan.
# BU_DAYS_CREDIT_OLDEST   : Age (days) of oldest bureau loan (length of credit file).
# BU_CREDIT_ENDDATE_MAX   : Farthest scheduled maturity among external credit obligations.
# BU_DAYS_UPDATE_RECENT   : Recency (days) of freshest credit bureau status update.
# BU_DISTINCT_CREDIT_TYPES: Diversity of external credit products (cards, mortgage, etc.).
# BU_N_MICROLOANS         : Count of high-cost microloans (classic financial stress signal).
# BU_BB_SHARE_DPD_MEAN    : Mean share of delinquent months across tracked bureau loans.
# BU_BB_SHARE_DPD_MAX     : Worst loan-level monthly delinquency rate in bureau_balance.
# BU_BB_WORST_STATUS_MEAN : Mean of worst monthly DPD severity (0-5) across loans.
# BU_BB_WORST_STATUS_MAX  : Peak monthly DPD severity (0-5) across all bureau loans.
# BU_BB_MONTHS_TOTAL      : Total tracked monthly bureau observations across loans.
# BU_BB_COVERAGE_SHARE    : Share of applicant's bureau loans having monthly balance logs.
# BU_HAS_BUREAU           : Binary flag (1/0) indicating whether applicant has bureau history.


def _get_peak_rss_mb() -> float | None:
    """Return peak process working set in MB on Windows (None if unavailable)."""
    try:
        from ctypes import wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = kernel32.GetCurrentProcess()
        if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 ** 2)
    except Exception:
        return None
    return None


def build_bureau_balance_agg(
    path: str | Path = DEFAULT_BUREAU_BALANCE_PATH,
    chunksize: int = 2_000_000,
) -> pd.DataFrame:
    """Aggregate bureau_balance.csv to SK_ID_BUREAU level via chunk-safe decomposable partials.

    Reads in chunks with downcast dtypes (int32/category), maps STATUS in {'1'..'5'}
    to numeric DPD severity 1..5 (treating '0', 'C', 'X' as 0 / non-delinquent),
    computes partial counts, sums, and maxes per chunk, and reduces across chunks so
    loans spanning chunk boundaries are aggregated identically to a full-table pass.
    """
    bb_path = Path(path)
    partials: list[pd.DataFrame] = []

    reader = pd.read_csv(
        bb_path,
        usecols=["SK_ID_BUREAU", "STATUS"],
        dtype={"SK_ID_BUREAU": "int32", "STATUS": "category"},
        chunksize=chunksize,
    )
    for chunk in reader:
        # Map categorical STATUS levels cleanly via category code lookup -> tiny int8 array
        if hasattr(chunk["STATUS"], "cat"):
            cat_to_dpd = np.array(
                [_DPD_STATUS_MAP.get(str(c), 0) for c in chunk["STATUS"].cat.categories],
                dtype=np.int8,
            )
            codes = chunk["STATUS"].cat.codes.to_numpy()
            dpd_arr = np.where(codes >= 0, cat_to_dpd[np.maximum(codes, 0)], np.int8(0)).astype(np.int8)
        else:
            dpd_arr = chunk["STATUS"].astype("str").map(_DPD_STATUS_MAP).fillna(0).to_numpy(dtype=np.int8)
        is_dpd = (dpd_arr > 0).astype(np.int32)

        tmp = pd.DataFrame({
            "SK_ID_BUREAU": chunk["SK_ID_BUREAU"].to_numpy(dtype=np.int32, copy=False),
            "months_count": np.ones(len(chunk), dtype=np.int32),
            "months_dpd": is_dpd,
            "worst_status": dpd_arr,
        })
        part = tmp.groupby("SK_ID_BUREAU", sort=False).agg(
            months_count=("months_count", "sum"),
            months_dpd=("months_dpd", "sum"),
            worst_status=("worst_status", "max"),
        )
        partials.append(part)
        del chunk, dpd_arr, is_dpd, tmp, part
        gc.collect()

    if not partials:
        empty = pd.DataFrame(
            columns=["months_count", "months_dpd", "share_dpd", "worst_status"],
            index=pd.Index([], name="SK_ID_BUREAU", dtype=np.int32),
        )
        return empty

    combined = pd.concat(partials, axis=0)
    del partials
    gc.collect()

    agg = combined.groupby(level=0, sort=True).agg(
        months_count=("months_count", "sum"),
        months_dpd=("months_dpd", "sum"),
        worst_status=("worst_status", "max"),
    )
    del combined
    gc.collect()

    agg["months_count"] = agg["months_count"].astype(np.int32)
    agg["months_dpd"] = agg["months_dpd"].astype(np.int32)
    agg["worst_status"] = agg["worst_status"].astype(np.int8)
    agg["share_dpd"] = _safe_divide(agg["months_dpd"], agg["months_count"])
    agg.index.name = "SK_ID_BUREAU"
    return agg[["months_count", "months_dpd", "share_dpd", "worst_status"]]


def build_bureau_features(
    bureau_path: str | Path = DEFAULT_BUREAU_PATH,
    bureau_balance_agg: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate bureau.csv + loan-level bureau_balance_agg to one row per SK_ID_CURR."""
    usecols = [
        "SK_ID_CURR",
        "SK_ID_BUREAU",
        "CREDIT_ACTIVE",
        "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE",
        "DAYS_CREDIT_ENDDATE",
        "AMT_CREDIT_MAX_OVERDUE",
        "CNT_CREDIT_PROLONG",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_LIMIT",
        "AMT_CREDIT_SUM_OVERDUE",
        "CREDIT_TYPE",
        "DAYS_CREDIT_UPDATE",
    ]
    dtypes = {
        "SK_ID_CURR": "int32",
        "SK_ID_BUREAU": "int32",
        "CREDIT_ACTIVE": "category",
        "DAYS_CREDIT": "int32",
        "CREDIT_DAY_OVERDUE": "int32",
        "DAYS_CREDIT_ENDDATE": "float32",
        "AMT_CREDIT_MAX_OVERDUE": "float32",
        "CNT_CREDIT_PROLONG": "int32",
        "AMT_CREDIT_SUM": "float32",
        "AMT_CREDIT_SUM_DEBT": "float32",
        "AMT_CREDIT_SUM_LIMIT": "float32",
        "AMT_CREDIT_SUM_OVERDUE": "float32",
        "CREDIT_TYPE": "category",
        "DAYS_CREDIT_UPDATE": "int32",
    }
    with open(Path(bureau_path), "rb") as f:
        bureau = pd.read_csv(f, usecols=usecols, dtype=dtypes)

    # Join loan-level monthly bureau_balance aggregates onto bureau loans
    if bureau_balance_agg is not None and len(bureau_balance_agg) > 0:
        bb_reset = bureau_balance_agg.reset_index()
        bb_reset["SK_ID_BUREAU"] = bb_reset["SK_ID_BUREAU"].astype(np.int32)
        bureau = bureau.merge(bb_reset, on="SK_ID_BUREAU", how="left")
        del bb_reset
        bureau["has_bb"] = bureau["months_count"].notna().astype(np.int8)
    else:
        bureau["months_count"] = np.float32(np.nan)
        bureau["share_dpd"] = np.float32(np.nan)
        bureau["worst_status"] = np.float32(np.nan)
        bureau["has_bb"] = np.int8(0)

    # Row-level boolean indicators before grouping to SK_ID_CURR
    ca_str = bureau["CREDIT_ACTIVE"].astype("str")
    ct_str = bureau["CREDIT_TYPE"].astype("str")
    bureau["is_active"] = (ca_str == "Active").astype(np.int8)
    bureau["is_closed"] = (ca_str == "Closed").astype(np.int8)
    bureau["is_bad_debt_or_sold"] = ca_str.isin(["Sold", "Bad debt"]).astype(np.int8)
    bureau["is_overdue"] = (bureau["CREDIT_DAY_OVERDUE"] > 0).astype(np.int8)
    bureau["is_microloan"] = (ct_str == "Microloan").astype(np.int8)
    bureau["active_debt"] = np.where(
        bureau["is_active"] == 1,
        bureau["AMT_CREDIT_SUM_DEBT"].fillna(np.float32(0.0)),
        np.float32(0.0),
    ).astype(np.float32)

    grp = bureau.groupby("SK_ID_CURR", sort=True)

    # Helper for min_count=1 sums so all-NaN loan balances remain honest NaN
    def sum_min1(col: str) -> pd.Series:
        return grp[col].sum(min_count=1).astype(np.float32)

    out = pd.DataFrame(index=grp.size().index)
    out.index.name = "SK_ID_CURR"

    out["BU_BUREAU_LOANS"] = grp["SK_ID_BUREAU"].count().astype(np.int32)
    out["BU_N_ACTIVE"] = grp["is_active"].sum().astype(np.int32)
    out["BU_N_CLOSED"] = grp["is_closed"].sum().astype(np.int32)
    out["BU_N_BAD_DEBT_OR_SOLD"] = grp["is_bad_debt_or_sold"].sum().astype(np.int32)
    out["BU_ACTIVE_RATIO"] = _safe_divide(out["BU_N_ACTIVE"], out["BU_BUREAU_LOANS"])

    out["BU_CREDIT_SUM_TOTAL"] = sum_min1("AMT_CREDIT_SUM")
    out["BU_CREDIT_SUM_MEAN"] = grp["AMT_CREDIT_SUM"].mean().astype(np.float32)
    out["BU_DEBT_TOTAL"] = sum_min1("AMT_CREDIT_SUM_DEBT")
    out["BU_DEBT_TO_CREDIT"] = _safe_divide(out["BU_DEBT_TOTAL"], out["BU_CREDIT_SUM_TOTAL"])
    out["BU_ACTIVE_DEBT_TOTAL"] = grp["active_debt"].sum().astype(np.float32)
    out["BU_CREDIT_LIMIT_TOTAL"] = sum_min1("AMT_CREDIT_SUM_LIMIT")

    out["BU_MAX_OVERDUE_DAYS"] = grp["CREDIT_DAY_OVERDUE"].max().astype(np.int32)
    out["BU_TOTAL_OVERDUE_AMT"] = sum_min1("AMT_CREDIT_SUM_OVERDUE")
    out["BU_MAX_OVERDUE_AMT"] = grp["AMT_CREDIT_MAX_OVERDUE"].max().astype(np.float32)
    out["BU_N_OVERDUE_LOANS"] = grp["is_overdue"].sum().astype(np.int32)
    out["BU_PROLONGATIONS_TOTAL"] = grp["CNT_CREDIT_PROLONG"].sum().astype(np.int32)

    out["BU_DAYS_CREDIT_RECENT"] = grp["DAYS_CREDIT"].max().astype(np.int32)
    out["BU_DAYS_CREDIT_OLDEST"] = grp["DAYS_CREDIT"].min().astype(np.int32)
    out["BU_CREDIT_ENDDATE_MAX"] = grp["DAYS_CREDIT_ENDDATE"].max().astype(np.float32)
    out["BU_DAYS_UPDATE_RECENT"] = grp["DAYS_CREDIT_UPDATE"].max().astype(np.int32)

    out["BU_DISTINCT_CREDIT_TYPES"] = grp["CREDIT_TYPE"].nunique().astype(np.int32)
    out["BU_N_MICROLOANS"] = grp["is_microloan"].sum().astype(np.int32)

    out["BU_BB_SHARE_DPD_MEAN"] = grp["share_dpd"].mean().astype(np.float32)
    out["BU_BB_SHARE_DPD_MAX"] = grp["share_dpd"].max().astype(np.float32)
    out["BU_BB_WORST_STATUS_MEAN"] = grp["worst_status"].mean().astype(np.float32)
    out["BU_BB_WORST_STATUS_MAX"] = grp["worst_status"].max().astype(np.float32)
    out["BU_BB_MONTHS_TOTAL"] = grp["months_count"].sum().astype(np.int32)
    out["BU_BB_COVERAGE_SHARE"] = grp["has_bb"].mean().astype(np.float32)

    del bureau, grp
    gc.collect()

    out = out.reset_index()
    out["SK_ID_CURR"] = out["SK_ID_CURR"].astype(np.int64)
    return out


def add_bureau_features(df: pd.DataFrame, bureau_features: pd.DataFrame) -> pd.DataFrame:
    """Left-merge applicant-level bureau features onto df without duplicating or reordering rows."""
    bf = bureau_features.copy()
    if "SK_ID_CURR" not in bf.columns and bf.index.name == "SK_ID_CURR":
        bf = bf.reset_index()
    if bf["SK_ID_CURR"].duplicated().any():
        raise AssertionError("bureau_features contains duplicate SK_ID_CURR keys.")

    orig_index = df.index
    orig_len = len(df)
    orig_ids = df["SK_ID_CURR"].to_numpy()

    merged = df.merge(bf, on="SK_ID_CURR", how="left")
    merged.index = orig_index

    if len(merged) != orig_len:
        raise AssertionError(f"Bureau merge altered row count: {orig_len} -> {len(merged)}")
    if not merged.index.equals(orig_index):
        raise AssertionError("Bureau merge altered DataFrame index order.")
    if not np.array_equal(merged["SK_ID_CURR"].to_numpy(), orig_ids):
        raise AssertionError("Bureau merge altered SK_ID_CURR row ordering.")

    # Binary flag distinguishing applicants with bureau records from thin-file applicants
    merged["BU_HAS_BUREAU"] = merged["BU_BUREAU_LOANS"].notna().astype(np.int8)

    # Count features are safely 0 for thin-file applicants; balances/ratios/days remain NaN
    for col in _BUREAU_COUNT_COLS:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0).astype(np.int32)

    return merged


def build_and_save_bureau_features(
    bureau_path: Path = DEFAULT_BUREAU_PATH,
    bureau_balance_path: Path = DEFAULT_BUREAU_BALANCE_PATH,
    out_path: Path = DEFAULT_BUREAU_OUT_PATH,
    chunksize: int = 2_000_000,
) -> dict[str, object]:
    """Build applicant-level bureau features from raw CSVs and persist as parquet."""
    t_start = time.perf_counter()

    bb_agg = build_bureau_balance_agg(bureau_balance_path, chunksize=chunksize)
    bb_loans = int(len(bb_agg))

    bureau_feats = build_bureau_features(bureau_path, bb_agg)
    del bb_agg
    gc.collect()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bureau_feats.to_parquet(out_path, engine="pyarrow", index=False)

    n_rows, n_cols = bureau_feats.shape
    n_features = n_cols - 1  # exclude SK_ID_CURR key
    del bureau_feats
    gc.collect()

    elapsed_s = float(time.perf_counter() - t_start)
    peak_rss_mb = _get_peak_rss_mb()

    return {
        "out_path": str(out_path),
        "bb_loans": bb_loans,
        "n_applicants": int(n_rows),
        "n_bureau_features": int(n_features),
        "elapsed_s": round(elapsed_s, 2),
        "peak_rss_mb": round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build credit-bureau feature table into data/bureau_features.parquet.")
    parser.add_argument("--bureau-path", type=Path, default=DEFAULT_BUREAU_PATH)
    parser.add_argument("--bureau-balance-path", type=Path, default=DEFAULT_BUREAU_BALANCE_PATH)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_BUREAU_OUT_PATH)
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    stats = build_and_save_bureau_features(
        bureau_path=args.bureau_path,
        bureau_balance_path=args.bureau_balance_path,
        out_path=args.out_path,
        chunksize=args.chunksize,
    )
    print("=== Day 5 Bureau Feature Build ===")
    print(f"bureau_balance loans aggregated : {stats['bb_loans']:,}")
    print(f"bureau applicants aggregated    : {stats['n_applicants']:,}")
    print(f"Bureau feature columns (BU_*)   : {stats['n_bureau_features']} (+1 BU_HAS_BUREAU on merge)")
    print(f"Output saved                    : {stats['out_path']}")
    print(f"Runtime                         : {stats['elapsed_s']:.1f}s")
    if stats["peak_rss_mb"] is not None:
        print(f"Peak process RSS                : {stats['peak_rss_mb']:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# Additional Auxiliary Table Aggregations & Assembly (Stateless, Day 6)
# ---------------------------------------------------------------------------

DEFAULT_PREVIOUS_PATH = PROJECT_ROOT / "data" / "previous_application.csv"
DEFAULT_INSTALLMENTS_PATH = PROJECT_ROOT / "data" / "installments_payments.csv"
DEFAULT_POS_PATH = PROJECT_ROOT / "data" / "POS_CASH_balance.csv"
DEFAULT_CC_PATH = PROJECT_ROOT / "data" / "credit_card_balance.csv"

DEFAULT_PREVIOUS_OUT_PATH = PROJECT_ROOT / "data" / "previous_features.parquet"
DEFAULT_INSTALLMENTS_OUT_PATH = PROJECT_ROOT / "data" / "installments_features.parquet"
DEFAULT_POS_OUT_PATH = PROJECT_ROOT / "data" / "pos_features.parquet"
DEFAULT_CC_OUT_PATH = PROJECT_ROOT / "data" / "cc_features.parquet"
DEFAULT_FEATURES_TRAIN_PATH = PROJECT_ROOT / "data" / "features_train.parquet"
DEFAULT_FEATURES_TEST_PATH = PROJECT_ROOT / "data" / "features_test.parquet"

_PA_SENTINEL = 365243
_PA_SENTINEL_DAYS_COLS: tuple[str, ...] = (
    "DAYS_FIRST_DRAWING",
    "DAYS_FIRST_DUE",
    "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE",
    "DAYS_TERMINATION",
)

_PA_COUNT_COLS: tuple[str, ...] = (
    "PA_N_APPS",
    "PA_N_APPROVED",
    "PA_N_REFUSED",
    "PA_N_CANCELED",
    "PA_N_UNUSED",
    "PA_N_APPS_LAST_365D",
    "PA_DISTINCT_CONTRACT_TYPES",
)

_INS_COUNT_COLS: tuple[str, ...] = (
    "INS_N_RECORDS",
    "INS_N_UNPAID",
    "INS_N_RECORDS_365D",
)

_POS_COUNT_COLS: tuple[str, ...] = (
    "POS_N_RECORDS",
    "POS_N_LOANS",
)

_CC_COUNT_COLS: tuple[str, ...] = (
    "CC_N_RECORDS",
)

# Column descriptions explaining underwriting utility for Day 6 features:
# PA_N_APPS                  : Total prior Home Credit loan applications (repeat-borrower intensity).
# PA_N_APPROVED              : Historical approved applications (proven prior underwriting passes).
# PA_N_REFUSED               : Historical rejected applications (adverse internal history).
# PA_N_CANCELED              : Prior applications canceled by the applicant before funding.
# PA_N_UNUSED                : Approved credit offers never drawn by the applicant.
# PA_REFUSED_RATIO           : Share of prior applications refused ("purani rejections ka ratio").
# PA_APPROVED_RATIO          : Share of prior applications approved by Home Credit.
# PA_AMT_APPLICATION_MEAN    : Average credit amount requested in previous applications.
# PA_AMT_APPLICATION_MAX     : Largest prior loan request at Home Credit.
# PA_CREDIT_TO_APP_MEAN      : Mean granted-to-requested ratio (partial approval / haircut signal).
# PA_DAYS_DECISION_MAX       : Recency (days) of latest previous application decision.
# PA_DAYS_DECISION_MIN       : Age (days) of earliest previous application (relationship tenure).
# PA_N_APPS_LAST_365D        : Previous application count in the last 12 months (velocity).
# PA_CNT_PAYMENT_MEAN        : Average installment term requested across prior applications.
# PA_DISTINCT_CONTRACT_TYPES : Count of distinct loan product types previously applied for.
# PA_DAYS_FIRST_DUE_MEAN     : Mean first-due offset across prior loans (365243 sentinel removed).
# PA_DAYS_TERMINATION_MAX    : Latest contract termination offset (365243 sentinel removed).
# HAS_PA                     : Binary flag (1/0) indicating prior Home Credit application history.
#
# INS_N_RECORDS              : Total scheduled/observed installment records across prior loans.
# INS_N_UNPAID               : Scheduled installments missing actual payment dates (unpaid).
# INS_DPD_MEAN               : Mean days past due across paid installments (chronic lateness).
# INS_DPD_MAX                : Maximum single-installment delay in days (peak delinquency).
# INS_DBD_MEAN               : Mean days paid before due date (payment discipline buffer).
# INS_SHARE_LATE             : Share of paid installments settled after due date (DPD > 0).
# INS_SHARE_UNDERPAID        : Share of paid installments short of billed amount ("kam payment").
# INS_PAYMENT_RATIO_MEAN     : Mean ratio of AMT_PAYMENT / AMT_INSTALMENT across bills.
# INS_PAYMENT_RATIO_MIN      : Worst single-installment payment-to-billed ratio.
# INS_UNDERPAID_AMT_TOTAL    : Cumulative currency shortfall across underpaid installments.
# INS_LATE_SHARE_365D        : Share of late paid installments in the last 365 days (recent risk).
# INS_DPD_MEAN_365D          : Mean days past due in the last 365 days (recent severity).
# INS_UNDERPAID_SHARE_365D   : Share of underpaid installments in the last 365 days.
# INS_N_RECORDS_365D         : Installment volume billed within the last 365 days.
# HAS_INS                    : Binary flag (1/0) indicating prior installment payment history.
#
# POS_N_RECORDS              : Total monthly POS/cash loan balance snapshots.
# POS_N_LOANS                : Distinct prior Home Credit POS/cash contracts.
# POS_SK_DPD_MEAN            : Mean monthly days past due on POS/cash loans.
# POS_SK_DPD_MAX             : Peak monthly days past due on POS/cash loans.
# POS_SK_DPD_DEF_MEAN        : Mean monthly DPD with small-debt tolerance on POS/cash loans.
# POS_SK_DPD_DEF_MAX         : Peak monthly DPD with small-debt tolerance on POS/cash loans.
# POS_SHARE_DPD              : Share of monthly POS records with SK_DPD > 0.
# POS_SHARE_ACTIVE           : Share of monthly POS records with Active contract status.
# POS_CNT_INST_FUTURE_MEAN   : Average remaining installments across monthly POS snapshots.
# POS_SHARE_DPD_12M          : Recent 12-month share of delinquent POS snapshots.
# POS_MONTHS_RECENT          : Freshness (months) of the latest POS/cash snapshot.
# HAS_POS                    : Binary flag (1/0) indicating prior POS/cash balance history.
#
# CC_N_RECORDS               : Total monthly credit-card statement snapshots.
# CC_UTILIZATION_MEAN        : Mean balance-to-limit credit card utilization ratio.
# CC_UTILIZATION_MAX         : Peak monthly credit card utilization (maxed-out signal).
# CC_SK_DPD_MEAN             : Mean monthly days past due on Home Credit credit cards.
# CC_SK_DPD_MAX              : Peak monthly days past due on Home Credit credit cards.
# CC_ATM_SHARE_MEAN          : Mean share of card drawings taken as ATM cash advances.
# CC_PAY_MIN_RATIO_MEAN      : Mean ratio of total card payment to minimum required due.
# CC_SHARE_DPD               : Share of card statement months with SK_DPD > 0.
# CC_UTILIZATION_MEAN_12M    : Recent 12-month average credit card utilization.
# CC_BALANCE_MEAN            : Average monthly revolving balance on Home Credit cards.
# CC_DRAWINGS_ATM_MEAN       : Mean monthly number of ATM cash drawings on credit card.
# HAS_CC                     : Binary flag (1/0) indicating prior Home Credit card history.


def _combine_partial_aggs(
    partials: list[pd.DataFrame],
    sum_cols: tuple[str, ...] = (),
    max_cols: tuple[str, ...] = (),
    min_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Combine chunk-level partial sums, maxima, and minima by SK_ID_CURR."""
    combined = pd.concat(partials, axis=0)
    del partials
    gc.collect()

    agg_spec: dict[str, str] = {}
    for col in sum_cols:
        agg_spec[col] = "sum"
    for col in max_cols:
        agg_spec[col] = "max"
    for col in min_cols:
        agg_spec[col] = "min"

    reduced = combined.groupby(level=0, sort=True).agg(agg_spec)
    del combined
    gc.collect()
    return reduced


def _add_sum_count_pair(
    frame: dict[str, np.ndarray],
    name: str,
    values: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> None:
    """Populate float64 partial sum and int32 non-null count arrays for exact chunked mean/sum."""
    vals_f64 = np.asarray(values, dtype=np.float64)
    if valid_mask is None:
        valid = np.isfinite(vals_f64)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(vals_f64)
    frame[f"{name}__sum"] = np.where(valid, vals_f64, 0.0)
    frame[f"{name}__cnt"] = valid.astype(np.int32)


def _mean_from_reduced(reduced: pd.DataFrame, name: str) -> pd.Series:
    """Compute exact chunk-safe mean = total_sum / total_count (NaN if count == 0)."""
    return _safe_divide(reduced[f"{name}__sum"], reduced[f"{name}__cnt"])


def _sum_min1_from_reduced(reduced: pd.DataFrame, name: str) -> pd.Series:
    """Compute exact min_count=1 sum from partial sum and count (NaN if count == 0)."""
    cnt = reduced[f"{name}__cnt"].to_numpy(dtype=np.int64, copy=False)
    tot = reduced[f"{name}__sum"].to_numpy(dtype=np.float64, copy=False)
    vals = np.where(cnt > 0, tot, np.nan).astype(np.float32)
    return pd.Series(vals, index=reduced.index, dtype=np.float32)


def build_previous_features(
    path: str | Path = DEFAULT_PREVIOUS_PATH,
    chunksize: int = 2_000_000,
) -> pd.DataFrame:
    """Aggregate previous_application.csv to one row per SK_ID_CURR (PA_* features)."""
    usecols = [
        "SK_ID_CURR",
        "NAME_CONTRACT_TYPE",
        "AMT_APPLICATION",
        "AMT_CREDIT",
        "NAME_CONTRACT_STATUS",
        "DAYS_DECISION",
        "CNT_PAYMENT",
        *_PA_SENTINEL_DAYS_COLS,
    ]
    dtypes = {
        "SK_ID_CURR": "int32",
        "NAME_CONTRACT_TYPE": "category",
        "AMT_APPLICATION": "float32",
        "AMT_CREDIT": "float32",
        "NAME_CONTRACT_STATUS": "category",
        "DAYS_DECISION": "int32",
        "CNT_PAYMENT": "float32",
        **{c: "float32" for c in _PA_SENTINEL_DAYS_COLS},
    }

    partials: list[pd.DataFrame] = []
    contract_pairs: list[pd.DataFrame] = []

    sum_bases = (
        "amt_app",
        "credit_to_app",
        "cnt_payment",
        "days_first_due",
    )
    sum_cols = (
        "n_apps",
        "n_approved",
        "n_refused",
        "n_canceled",
        "n_unused",
        "n_apps_365d",
        *(f"{b}__sum" for b in sum_bases),
        *(f"{b}__cnt" for b in sum_bases),
    )
    max_cols = ("amt_app_max", "days_decision_max", "days_termination_max")
    min_cols = ("days_decision_min",)

    reader = pd.read_csv(Path(path), usecols=usecols, dtype=dtypes, chunksize=chunksize)
    for chunk in reader:
        # Clean 365243 placeholder across all 5 previous_application DAYS_* columns
        for dcol in _PA_SENTINEL_DAYS_COLS:
            if dcol in chunk.columns:
                chunk[dcol] = chunk[dcol].where(chunk[dcol] != _PA_SENTINEL, np.float32(np.nan))

        status_s = chunk["NAME_CONTRACT_STATUS"].astype("str")
        app_arr = chunk["AMT_APPLICATION"].to_numpy(dtype=np.float64, copy=False)
        cred_arr = chunk["AMT_CREDIT"].to_numpy(dtype=np.float64, copy=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            valid_c2a = np.isfinite(cred_arr) & np.isfinite(app_arr) & (app_arr > 0.0)
            c2a_arr = np.where(valid_c2a, cred_arr / app_arr, np.nan)

        contract_pairs.append(
            chunk[["SK_ID_CURR", "NAME_CONTRACT_TYPE"]]
            .dropna(subset=["NAME_CONTRACT_TYPE"])
            .assign(NAME_CONTRACT_TYPE=lambda d: d["NAME_CONTRACT_TYPE"].astype("str"))
            .drop_duplicates()
        )

        frame: dict[str, np.ndarray] = {
            "SK_ID_CURR": chunk["SK_ID_CURR"].to_numpy(dtype=np.int32, copy=False),
            "n_apps": np.ones(len(chunk), dtype=np.int32),
            "n_approved": (status_s == "Approved").to_numpy(dtype=np.int32),
            "n_refused": (status_s == "Refused").to_numpy(dtype=np.int32),
            "n_canceled": (status_s == "Canceled").to_numpy(dtype=np.int32),
            "n_unused": (status_s == "Unused offer").to_numpy(dtype=np.int32),
            "n_apps_365d": (chunk["DAYS_DECISION"].to_numpy() > -365).astype(np.int32),
            "amt_app_max": app_arr.astype(np.float32),
            "days_decision_max": chunk["DAYS_DECISION"].to_numpy(dtype=np.int32, copy=False),
            "days_decision_min": chunk["DAYS_DECISION"].to_numpy(dtype=np.int32, copy=False),
            "days_termination_max": chunk["DAYS_TERMINATION"].to_numpy(dtype=np.float32, copy=False),
        }
        _add_sum_count_pair(frame, "amt_app", app_arr)
        _add_sum_count_pair(frame, "credit_to_app", c2a_arr)
        _add_sum_count_pair(frame, "cnt_payment", chunk["CNT_PAYMENT"].to_numpy(dtype=np.float64, copy=False))
        _add_sum_count_pair(frame, "days_first_due", chunk["DAYS_FIRST_DUE"].to_numpy(dtype=np.float64, copy=False))

        tmp = pd.DataFrame(frame)
        agg_dict = {
            **{c: "sum" for c in sum_cols},
            **{c: "max" for c in max_cols},
            **{c: "min" for c in min_cols},
        }
        partials.append(tmp.groupby("SK_ID_CURR", sort=False).agg(agg_dict))
        del chunk, status_s, app_arr, cred_arr, c2a_arr, frame, tmp
        gc.collect()

    reduced = _combine_partial_aggs(partials, sum_cols=sum_cols, max_cols=max_cols, min_cols=min_cols)
    distinct_ct = (
        pd.concat(contract_pairs, axis=0)
        .drop_duplicates()
        .groupby("SK_ID_CURR", sort=True)
        .size()
        .reindex(reduced.index, fill_value=0)
    )
    del contract_pairs
    gc.collect()

    out = pd.DataFrame(index=reduced.index)
    out.index.name = "SK_ID_CURR"
    out["PA_N_APPS"] = reduced["n_apps"].astype(np.int32)
    out["PA_N_APPROVED"] = reduced["n_approved"].astype(np.int32)
    out["PA_N_REFUSED"] = reduced["n_refused"].astype(np.int32)
    out["PA_N_CANCELED"] = reduced["n_canceled"].astype(np.int32)
    out["PA_N_UNUSED"] = reduced["n_unused"].astype(np.int32)
    out["PA_REFUSED_RATIO"] = _safe_divide(out["PA_N_REFUSED"], out["PA_N_APPS"])
    out["PA_APPROVED_RATIO"] = _safe_divide(out["PA_N_APPROVED"], out["PA_N_APPS"])
    out["PA_AMT_APPLICATION_MEAN"] = _mean_from_reduced(reduced, "amt_app")
    out["PA_AMT_APPLICATION_MAX"] = reduced["amt_app_max"].astype(np.float32)
    out["PA_CREDIT_TO_APP_MEAN"] = _mean_from_reduced(reduced, "credit_to_app")
    out["PA_DAYS_DECISION_MAX"] = reduced["days_decision_max"].astype(np.int32)
    out["PA_DAYS_DECISION_MIN"] = reduced["days_decision_min"].astype(np.int32)
    out["PA_N_APPS_LAST_365D"] = reduced["n_apps_365d"].astype(np.int32)
    out["PA_CNT_PAYMENT_MEAN"] = _mean_from_reduced(reduced, "cnt_payment")
    out["PA_DISTINCT_CONTRACT_TYPES"] = distinct_ct.astype(np.int32)
    out["PA_DAYS_FIRST_DUE_MEAN"] = _mean_from_reduced(reduced, "days_first_due")
    out["PA_DAYS_TERMINATION_MAX"] = reduced["days_termination_max"].astype(np.float32)

    del reduced, distinct_ct
    gc.collect()
    out = out.reset_index()
    out["SK_ID_CURR"] = out["SK_ID_CURR"].astype(np.int64)
    return out


def build_installments_features(
    path: str | Path = DEFAULT_INSTALLMENTS_PATH,
    chunksize: int = 2_000_000,
) -> pd.DataFrame:
    """Aggregate installments_payments.csv to one row per SK_ID_CURR (INS_* features)."""
    usecols = [
        "SK_ID_CURR",
        "DAYS_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "AMT_INSTALMENT",
        "AMT_PAYMENT",
    ]
    dtypes = {
        "SK_ID_CURR": "int32",
        "DAYS_INSTALMENT": "float32",
        "DAYS_ENTRY_PAYMENT": "float32",
        "AMT_INSTALMENT": "float32",
        "AMT_PAYMENT": "float32",
    }

    partials: list[pd.DataFrame] = []
    sum_bases = (
        "dpd",
        "dbd",
        "late",
        "underpaid",
        "pay_ratio",
        "underpaid_amt",
        "late_365d",
        "dpd_365d",
        "underpaid_365d",
    )
    sum_cols = (
        "n_records",
        "n_unpaid",
        "n_records_365d",
        *(f"{b}__sum" for b in sum_bases),
        *(f"{b}__cnt" for b in sum_bases),
    )
    max_cols = ("dpd_max",)
    min_cols = ("pay_ratio_min",)

    reader = pd.read_csv(Path(path), usecols=usecols, dtype=dtypes, chunksize=chunksize)
    for chunk in reader:
        d_inst = chunk["DAYS_INSTALMENT"].to_numpy(dtype=np.float64, copy=False)
        d_entry = chunk["DAYS_ENTRY_PAYMENT"].to_numpy(dtype=np.float64, copy=False)
        a_inst = chunk["AMT_INSTALMENT"].to_numpy(dtype=np.float64, copy=False)
        a_pay = chunk["AMT_PAYMENT"].to_numpy(dtype=np.float64, copy=False)

        # Unpaid rows (missing DAYS_ENTRY_PAYMENT) are counted separately, never as on-time
        unpaid_mask = ~np.isfinite(d_entry)
        paid_obs = np.isfinite(d_entry) & np.isfinite(d_inst)
        amt_obs = np.isfinite(a_pay) & np.isfinite(a_inst)
        recent_mask = np.isfinite(d_inst) & (d_inst > -365.0)

        with np.errstate(divide="ignore", invalid="ignore"):
            dpd = np.where(paid_obs, np.maximum(d_entry - d_inst, 0.0), np.nan)
            dbd = np.where(paid_obs, np.maximum(d_inst - d_entry, 0.0), np.nan)
            late = np.where(paid_obs, (dpd > 0.0).astype(np.float64), np.nan)

            valid_pr = amt_obs & (a_inst > 0.0)
            pay_ratio = np.where(valid_pr, a_pay / a_inst, np.nan)
            pay_ratio = np.where(np.isfinite(pay_ratio), pay_ratio, np.nan)
            underpaid = np.where(amt_obs, (a_pay < a_inst).astype(np.float64), np.nan)
            underpaid_amt = np.where(amt_obs, np.maximum(a_inst - a_pay, 0.0), np.nan)

        frame: dict[str, np.ndarray] = {
            "SK_ID_CURR": chunk["SK_ID_CURR"].to_numpy(dtype=np.int32, copy=False),
            "n_records": np.ones(len(chunk), dtype=np.int32),
            "n_unpaid": unpaid_mask.astype(np.int32),
            "n_records_365d": recent_mask.astype(np.int32),
            "dpd_max": dpd.astype(np.float32),
            "pay_ratio_min": pay_ratio.astype(np.float32),
        }
        _add_sum_count_pair(frame, "dpd", dpd)
        _add_sum_count_pair(frame, "dbd", dbd)
        _add_sum_count_pair(frame, "late", late)
        _add_sum_count_pair(frame, "underpaid", underpaid)
        _add_sum_count_pair(frame, "pay_ratio", pay_ratio)
        _add_sum_count_pair(frame, "underpaid_amt", underpaid_amt)
        _add_sum_count_pair(frame, "late_365d", late, valid_mask=recent_mask)
        _add_sum_count_pair(frame, "dpd_365d", dpd, valid_mask=recent_mask)
        _add_sum_count_pair(frame, "underpaid_365d", underpaid, valid_mask=recent_mask)

        tmp = pd.DataFrame(frame)
        agg_dict = {
            **{c: "sum" for c in sum_cols},
            **{c: "max" for c in max_cols},
            **{c: "min" for c in min_cols},
        }
        partials.append(tmp.groupby("SK_ID_CURR", sort=False).agg(agg_dict))
        del chunk, d_inst, d_entry, a_inst, a_pay, dpd, dbd, late, pay_ratio, underpaid, underpaid_amt, frame, tmp
        gc.collect()

    reduced = _combine_partial_aggs(partials, sum_cols=sum_cols, max_cols=max_cols, min_cols=min_cols)

    out = pd.DataFrame(index=reduced.index)
    out.index.name = "SK_ID_CURR"
    out["INS_N_RECORDS"] = reduced["n_records"].astype(np.int32)
    out["INS_N_UNPAID"] = reduced["n_unpaid"].astype(np.int32)
    out["INS_DPD_MEAN"] = _mean_from_reduced(reduced, "dpd")
    out["INS_DPD_MAX"] = reduced["dpd_max"].astype(np.float32)
    out["INS_DBD_MEAN"] = _mean_from_reduced(reduced, "dbd")
    out["INS_SHARE_LATE"] = _mean_from_reduced(reduced, "late")
    out["INS_SHARE_UNDERPAID"] = _mean_from_reduced(reduced, "underpaid")
    out["INS_PAYMENT_RATIO_MEAN"] = _mean_from_reduced(reduced, "pay_ratio")
    out["INS_PAYMENT_RATIO_MIN"] = reduced["pay_ratio_min"].astype(np.float32)
    out["INS_UNDERPAID_AMT_TOTAL"] = _sum_min1_from_reduced(reduced, "underpaid_amt")
    out["INS_LATE_SHARE_365D"] = _mean_from_reduced(reduced, "late_365d")
    out["INS_DPD_MEAN_365D"] = _mean_from_reduced(reduced, "dpd_365d")
    out["INS_UNDERPAID_SHARE_365D"] = _mean_from_reduced(reduced, "underpaid_365d")
    out["INS_N_RECORDS_365D"] = reduced["n_records_365d"].astype(np.int32)

    del reduced
    gc.collect()
    out = out.reset_index()
    out["SK_ID_CURR"] = out["SK_ID_CURR"].astype(np.int64)
    return out


def build_pos_features(
    path: str | Path = DEFAULT_POS_PATH,
    chunksize: int = 2_000_000,
) -> pd.DataFrame:
    """Aggregate POS_CASH_balance.csv to one row per SK_ID_CURR (POS_* features)."""
    usecols = [
        "SK_ID_PREV",
        "SK_ID_CURR",
        "MONTHS_BALANCE",
        "CNT_INSTALMENT_FUTURE",
        "NAME_CONTRACT_STATUS",
        "SK_DPD",
        "SK_DPD_DEF",
    ]
    dtypes = {
        "SK_ID_PREV": "int32",
        "SK_ID_CURR": "int32",
        "MONTHS_BALANCE": "int16",
        "CNT_INSTALMENT_FUTURE": "float32",
        "NAME_CONTRACT_STATUS": "category",
        "SK_DPD": "int32",
        "SK_DPD_DEF": "int32",
    }

    partials: list[pd.DataFrame] = []
    loan_pairs: list[pd.DataFrame] = []
    sum_bases = (
        "sk_dpd",
        "sk_dpd_def",
        "is_dpd",
        "is_active",
        "cnt_inst_future",
        "is_dpd_12m",
    )
    sum_cols = ("n_records", *(f"{b}__sum" for b in sum_bases), *(f"{b}__cnt" for b in sum_bases))
    max_cols = ("sk_dpd_max", "sk_dpd_def_max", "months_recent")

    reader = pd.read_csv(Path(path), usecols=usecols, dtype=dtypes, chunksize=chunksize)
    for chunk in reader:
        loan_pairs.append(chunk[["SK_ID_CURR", "SK_ID_PREV"]].drop_duplicates())

        dpd = chunk["SK_DPD"].to_numpy(dtype=np.float64, copy=False)
        dpd_def = chunk["SK_DPD_DEF"].to_numpy(dtype=np.float64, copy=False)
        months = chunk["MONTHS_BALANCE"].to_numpy(dtype=np.int16, copy=False)
        status_s = chunk["NAME_CONTRACT_STATUS"].astype("str")
        is_dpd = (dpd > 0.0).astype(np.float64)
        is_active = (status_s == "Active").to_numpy(dtype=np.float64)
        recent_mask = months > -12

        frame: dict[str, np.ndarray] = {
            "SK_ID_CURR": chunk["SK_ID_CURR"].to_numpy(dtype=np.int32, copy=False),
            "n_records": np.ones(len(chunk), dtype=np.int32),
            "sk_dpd_max": chunk["SK_DPD"].to_numpy(dtype=np.int32, copy=False),
            "sk_dpd_def_max": chunk["SK_DPD_DEF"].to_numpy(dtype=np.int32, copy=False),
            "months_recent": months,
        }
        _add_sum_count_pair(frame, "sk_dpd", dpd)
        _add_sum_count_pair(frame, "sk_dpd_def", dpd_def)
        _add_sum_count_pair(frame, "is_dpd", is_dpd)
        _add_sum_count_pair(frame, "is_active", is_active)
        _add_sum_count_pair(
            frame,
            "cnt_inst_future",
            chunk["CNT_INSTALMENT_FUTURE"].to_numpy(dtype=np.float64, copy=False),
        )
        _add_sum_count_pair(frame, "is_dpd_12m", is_dpd, valid_mask=recent_mask)

        tmp = pd.DataFrame(frame)
        agg_dict = {**{c: "sum" for c in sum_cols}, **{c: "max" for c in max_cols}}
        partials.append(tmp.groupby("SK_ID_CURR", sort=False).agg(agg_dict))
        del chunk, dpd, dpd_def, months, status_s, is_dpd, is_active, frame, tmp
        gc.collect()

    reduced = _combine_partial_aggs(partials, sum_cols=sum_cols, max_cols=max_cols)
    n_loans = (
        pd.concat(loan_pairs, axis=0)
        .drop_duplicates()
        .groupby("SK_ID_CURR", sort=True)
        .size()
        .reindex(reduced.index, fill_value=0)
    )
    del loan_pairs
    gc.collect()

    out = pd.DataFrame(index=reduced.index)
    out.index.name = "SK_ID_CURR"
    out["POS_N_RECORDS"] = reduced["n_records"].astype(np.int32)
    out["POS_N_LOANS"] = n_loans.astype(np.int32)
    out["POS_SK_DPD_MEAN"] = _mean_from_reduced(reduced, "sk_dpd")
    out["POS_SK_DPD_MAX"] = reduced["sk_dpd_max"].astype(np.int32)
    out["POS_SK_DPD_DEF_MEAN"] = _mean_from_reduced(reduced, "sk_dpd_def")
    out["POS_SK_DPD_DEF_MAX"] = reduced["sk_dpd_def_max"].astype(np.int32)
    out["POS_SHARE_DPD"] = _mean_from_reduced(reduced, "is_dpd")
    out["POS_SHARE_ACTIVE"] = _mean_from_reduced(reduced, "is_active")
    out["POS_CNT_INST_FUTURE_MEAN"] = _mean_from_reduced(reduced, "cnt_inst_future")
    out["POS_SHARE_DPD_12M"] = _mean_from_reduced(reduced, "is_dpd_12m")
    out["POS_MONTHS_RECENT"] = reduced["months_recent"].astype(np.int32)

    del reduced, n_loans
    gc.collect()
    out = out.reset_index()
    out["SK_ID_CURR"] = out["SK_ID_CURR"].astype(np.int64)
    return out


def build_cc_features(
    path: str | Path = DEFAULT_CC_PATH,
    chunksize: int = 2_000_000,
) -> pd.DataFrame:
    """Aggregate credit_card_balance.csv to one row per SK_ID_CURR (CC_* features)."""
    usecols = [
        "SK_ID_CURR",
        "MONTHS_BALANCE",
        "AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_DRAWINGS_ATM_CURRENT",
        "AMT_DRAWINGS_CURRENT",
        "AMT_INST_MIN_REGULARITY",
        "AMT_PAYMENT_TOTAL_CURRENT",
        "CNT_DRAWINGS_ATM_CURRENT",
        "SK_DPD",
    ]
    dtypes = {
        "SK_ID_CURR": "int32",
        "MONTHS_BALANCE": "int16",
        "AMT_BALANCE": "float32",
        "AMT_CREDIT_LIMIT_ACTUAL": "float32",
        "AMT_DRAWINGS_ATM_CURRENT": "float32",
        "AMT_DRAWINGS_CURRENT": "float32",
        "AMT_INST_MIN_REGULARITY": "float32",
        "AMT_PAYMENT_TOTAL_CURRENT": "float32",
        "CNT_DRAWINGS_ATM_CURRENT": "float32",
        "SK_DPD": "int32",
    }

    partials: list[pd.DataFrame] = []
    sum_bases = (
        "util",
        "sk_dpd",
        "atm_share",
        "pay_min_ratio",
        "is_dpd",
        "util_12m",
        "balance",
        "cnt_atm",
    )
    sum_cols = ("n_records", *(f"{b}__sum" for b in sum_bases), *(f"{b}__cnt" for b in sum_bases))
    max_cols = ("util_max", "sk_dpd_max")

    reader = pd.read_csv(Path(path), usecols=usecols, dtype=dtypes, chunksize=chunksize)
    for chunk in reader:
        bal = chunk["AMT_BALANCE"].to_numpy(dtype=np.float64, copy=False)
        lim = chunk["AMT_CREDIT_LIMIT_ACTUAL"].to_numpy(dtype=np.float64, copy=False)
        atm_draw = chunk["AMT_DRAWINGS_ATM_CURRENT"].to_numpy(dtype=np.float64, copy=False)
        tot_draw = chunk["AMT_DRAWINGS_CURRENT"].to_numpy(dtype=np.float64, copy=False)
        pay_tot = chunk["AMT_PAYMENT_TOTAL_CURRENT"].to_numpy(dtype=np.float64, copy=False)
        min_reg = chunk["AMT_INST_MIN_REGULARITY"].to_numpy(dtype=np.float64, copy=False)
        dpd = chunk["SK_DPD"].to_numpy(dtype=np.float64, copy=False)
        months = chunk["MONTHS_BALANCE"].to_numpy(dtype=np.int16, copy=False)
        recent_mask = months > -12

        with np.errstate(divide="ignore", invalid="ignore"):
            util = np.where(np.isfinite(bal) & np.isfinite(lim) & (lim > 0.0), bal / lim, np.nan)
            util = np.where(np.isfinite(util), util, np.nan)

            atm_share = np.where(
                np.isfinite(atm_draw) & np.isfinite(tot_draw) & (tot_draw > 0.0),
                atm_draw / tot_draw,
                np.nan,
            )
            atm_share = np.where(np.isfinite(atm_share), atm_share, np.nan)

            pay_min_ratio = np.where(
                np.isfinite(pay_tot) & np.isfinite(min_reg) & (min_reg > 0.0),
                pay_tot / min_reg,
                np.nan,
            )
            pay_min_ratio = np.where(np.isfinite(pay_min_ratio), pay_min_ratio, np.nan)

        frame: dict[str, np.ndarray] = {
            "SK_ID_CURR": chunk["SK_ID_CURR"].to_numpy(dtype=np.int32, copy=False),
            "n_records": np.ones(len(chunk), dtype=np.int32),
            "util_max": util.astype(np.float32),
            "sk_dpd_max": chunk["SK_DPD"].to_numpy(dtype=np.int32, copy=False),
        }
        _add_sum_count_pair(frame, "util", util)
        _add_sum_count_pair(frame, "sk_dpd", dpd)
        _add_sum_count_pair(frame, "atm_share", atm_share)
        _add_sum_count_pair(frame, "pay_min_ratio", pay_min_ratio)
        _add_sum_count_pair(frame, "is_dpd", (dpd > 0.0).astype(np.float64))
        _add_sum_count_pair(frame, "util_12m", util, valid_mask=recent_mask)
        _add_sum_count_pair(frame, "balance", bal)
        _add_sum_count_pair(frame, "cnt_atm", chunk["CNT_DRAWINGS_ATM_CURRENT"].to_numpy(dtype=np.float64, copy=False))

        tmp = pd.DataFrame(frame)
        agg_dict = {**{c: "sum" for c in sum_cols}, **{c: "max" for c in max_cols}}
        partials.append(tmp.groupby("SK_ID_CURR", sort=False).agg(agg_dict))
        del chunk, bal, lim, atm_draw, tot_draw, pay_tot, min_reg, dpd, months, util, atm_share, pay_min_ratio, frame, tmp
        gc.collect()

    reduced = _combine_partial_aggs(partials, sum_cols=sum_cols, max_cols=max_cols)

    out = pd.DataFrame(index=reduced.index)
    out.index.name = "SK_ID_CURR"
    out["CC_N_RECORDS"] = reduced["n_records"].astype(np.int32)
    out["CC_UTILIZATION_MEAN"] = _mean_from_reduced(reduced, "util")
    out["CC_UTILIZATION_MAX"] = reduced["util_max"].astype(np.float32)
    out["CC_SK_DPD_MEAN"] = _mean_from_reduced(reduced, "sk_dpd")
    out["CC_SK_DPD_MAX"] = reduced["sk_dpd_max"].astype(np.int32)
    out["CC_ATM_SHARE_MEAN"] = _mean_from_reduced(reduced, "atm_share")
    out["CC_PAY_MIN_RATIO_MEAN"] = _mean_from_reduced(reduced, "pay_min_ratio")
    out["CC_SHARE_DPD"] = _mean_from_reduced(reduced, "is_dpd")
    out["CC_UTILIZATION_MEAN_12M"] = _mean_from_reduced(reduced, "util_12m")
    out["CC_BALANCE_MEAN"] = _mean_from_reduced(reduced, "balance")
    out["CC_DRAWINGS_ATM_MEAN"] = _mean_from_reduced(reduced, "cnt_atm")

    del reduced
    gc.collect()
    out = out.reset_index()
    out["SK_ID_CURR"] = out["SK_ID_CURR"].astype(np.int64)
    return out


def _merge_applicant_block(
    df: pd.DataFrame,
    block_df: pd.DataFrame,
    indicator_col: str,
    anchor_col: str,
    count_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Left-merge one applicant-level feature table preserving exact rows and order."""
    blk = block_df.copy()
    if "SK_ID_CURR" not in blk.columns and blk.index.name == "SK_ID_CURR":
        blk = blk.reset_index()
    if blk["SK_ID_CURR"].duplicated().any():
        raise AssertionError(f"{indicator_col}: block table contains duplicate SK_ID_CURR keys.")

    orig_index = df.index
    orig_len = len(df)
    orig_ids = df["SK_ID_CURR"].to_numpy()

    merged = df.merge(blk, on="SK_ID_CURR", how="left")
    merged.index = orig_index

    if len(merged) != orig_len:
        raise AssertionError(f"{indicator_col} merge altered row count: {orig_len} -> {len(merged)}")
    if not merged.index.equals(orig_index):
        raise AssertionError(f"{indicator_col} merge altered index order.")
    if not np.array_equal(merged["SK_ID_CURR"].to_numpy(), orig_ids):
        raise AssertionError(f"{indicator_col} merge altered SK_ID_CURR ordering.")

    merged[indicator_col] = merged[anchor_col].notna().astype(np.int8)
    for col in count_cols:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0).astype(np.int32)

    return merged


def build_feature_table(
    df: pd.DataFrame,
    *,
    bureau_features: pd.DataFrame | None = None,
    previous_features: pd.DataFrame | None = None,
    installments_features: pd.DataFrame | None = None,
    pos_features: pd.DataFrame | None = None,
    cc_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble full stateless feature table (ratios + BU + PA + INS + POS + CC).

    Applies add_ratios and merges all five auxiliary applicant-level tables one
    block at a time (freeing cached blocks between merges). Preserves TARGET and
    DROP_COLS so downstream CV pipelines can extract X, y and Day 12 audits can
    inspect protected attributes.
    """
    out = add_ratios(df)

    bu_df = bureau_features if bureau_features is not None else pd.read_parquet(DEFAULT_BUREAU_OUT_PATH)
    out = add_bureau_features(out, bu_df)
    if bureau_features is None:
        del bu_df
        gc.collect()

    block_specs = (
        (previous_features, DEFAULT_PREVIOUS_OUT_PATH, "HAS_PA", "PA_N_APPS", _PA_COUNT_COLS),
        (installments_features, DEFAULT_INSTALLMENTS_OUT_PATH, "HAS_INS", "INS_N_RECORDS", _INS_COUNT_COLS),
        (pos_features, DEFAULT_POS_OUT_PATH, "HAS_POS", "POS_N_RECORDS", _POS_COUNT_COLS),
        (cc_features, DEFAULT_CC_OUT_PATH, "HAS_CC", "CC_N_RECORDS", _CC_COUNT_COLS),
    )
    for provided, cache_path, ind_col, anchor_col, cnt_cols in block_specs:
        blk = provided if provided is not None else pd.read_parquet(cache_path)
        out = _merge_applicant_block(out, blk, ind_col, anchor_col, cnt_cols)
        if provided is None:
            del blk
            gc.collect()

    # Downcast float64 features to float32 while preserving integer/ID/target dtypes
    for col in out.select_dtypes(include=["float64"]).columns:
        out[col] = out[col].astype(np.float32)

    return out
