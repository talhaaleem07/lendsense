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
