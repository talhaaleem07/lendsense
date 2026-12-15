"""Stateless data loading, cleaning, and stratified train/test splitting for LendSense.

All cleaning rules here are strictly row-independent (stateless) so zero
distribution statistics leak from the held-out test set. Stateful transforms
(imputation, winsorization caps, scaling, and categorical encoding) belong in
CV-fold pipelines from Day 4 onward.
"""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.15
DAYS_EMPLOYED_SENTINEL = 365243
DAYS_PER_YEAR = 365.25

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "application_train.csv"
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "train.parquet"
DEFAULT_TEST_PATH = PROJECT_ROOT / "data" / "test.parquet"

POSITIVE_AMOUNT_COLS = (
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
)
NON_POSITIVE_DAY_COLS = (
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE",
)
EXT_SOURCE_COLS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")

# Subset of columns needed when auditing cleaning rule counts on the train slice
AUDIT_COLS = tuple(
    dict.fromkeys([
        "DAYS_EMPLOYED",
        "DAYS_BIRTH",
        "CODE_GENDER",
        "OWN_CAR_AGE",
        "CNT_CHILDREN",
        "CNT_FAM_MEMBERS",
        *POSITIVE_AMOUNT_COLS,
        *NON_POSITIVE_DAY_COLS,
        *EXT_SOURCE_COLS,
    ])
)

logger = logging.getLogger(__name__)


def load_raw(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load the raw application CSV using a memory-safe serial fallback.

    On tight-RAM machines, pandas 3.x parallel CSV reading can raise MemoryError
    (including numpy's _ArrayMemoryError). Opening the file in binary mode and
    passing the stream forces the lower-memory serial C parser.
    """
    csv_path = Path(path)
    try:
        return pd.read_csv(csv_path)
    except MemoryError:
        with open(csv_path, "rb") as f:
            return pd.read_csv(f)


def _compute_rule_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute boolean masks for every stateless cleaning rule without mutating df.

    Each mask identifies rows containing an impossible or sentinel value that
    should be set to NaN independently of all other rows.
    """
    idx = df.index
    masks: dict[str, pd.Series] = {}

    # Rule 1: DAYS_EMPLOYED == 365243 (~1,000.7 yrs in the future) is a Home Credit
    # sentinel for Pensioner/Unemployed applicants; valid values are negative days.
    if "DAYS_EMPLOYED" in df.columns:
        masks["days_employed_sentinel"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).fillna(False)

    # Rule 2: CODE_GENDER == "XNA" represents unspecified gender (2 train rows);
    # convert to NaN while leaving ORGANIZATION_TYPE == "XNA" intact as a valid group.
    if "CODE_GENDER" in df.columns:
        masks["code_gender_xna"] = (df["CODE_GENDER"] == "XNA").fillna(False)

    # Rule 3: OWN_CAR_AGE < 0 or older than the applicant's lifetime is physically
    # impossible / data-entry artifact (e.g. 2-digit year suffix -> age 64/65 or 91).
    if "OWN_CAR_AGE" in df.columns:
        car_bad = (df["OWN_CAR_AGE"] < 0).fillna(False)
        if "DAYS_BIRTH" in df.columns:
            valid_birth = df["DAYS_BIRTH"].notna() & (df["DAYS_BIRTH"] < 0)
            age_years = -df["DAYS_BIRTH"] / DAYS_PER_YEAR
            car_bad = car_bad | (valid_birth & (df["OWN_CAR_AGE"] > age_years)).fillna(False)
        masks["own_car_age_impossible"] = car_bad

    # Rule 4: Stateless physical/domain bounds from Day 2 schema assertions.
    # Days relative to application cannot be positive; DAYS_BIRTH must be < 0.
    if "DAYS_BIRTH" in df.columns:
        masks["days_birth_non_negative"] = (df["DAYS_BIRTH"] >= 0).fillna(False)

    for col in NON_POSITIVE_DAY_COLS:
        if col in df.columns:
            masks[f"{col.lower()}_future"] = (df[col] > 0).fillna(False)

    # Monetary amounts must be strictly positive when present.
    for col in POSITIVE_AMOUNT_COLS:
        if col in df.columns:
            masks[f"{col.lower()}_non_positive"] = (df[col] <= 0).fillna(False)

    # Family/child counts cannot be negative (and family size must be >= 1).
    if "CNT_CHILDREN" in df.columns:
        masks["cnt_children_negative"] = (df["CNT_CHILDREN"] < 0).fillna(False)
    if "CNT_FAM_MEMBERS" in df.columns:
        masks["cnt_fam_members_non_positive"] = (df["CNT_FAM_MEMBERS"] <= 0).fillna(False)

    # External normalized scores must lie within [0, 1].
    for col in EXT_SOURCE_COLS:
        if col in df.columns:
            masks[f"{col.lower()}_out_of_range"] = ((df[col] < 0.0) | (df[col] > 1.0)).fillna(False)

    # Ensure every mask aligns to the input index as bool
    return {name: m.reindex(idx, fill_value=False).astype(bool) for name, m in masks.items()}


def count_rule_impacts(df: pd.DataFrame) -> dict[str, int]:
    """Return aggregate row counts triggered by each cleaning rule (no raw rows or IDs)."""
    masks = _compute_rule_masks(df)
    return {name: int(mask.sum()) for name, mask in masks.items()}


def clean(df: pd.DataFrame, *, log_counts: bool = False) -> pd.DataFrame:
    """Apply stateless, row-independent cleaning rules to a raw application frame.

    Cleaning rules implemented (no rows or existing columns are dropped):
    1. DAYS_EMPLOYED == 365243 -> NaN, plus binary flag DAYS_EMPLOYED_ANOM (0/1).
       Reason: 365243 is an artificial placeholder (~1,000.7 yrs in the future) for
       pensioners/unemployed; keeping it distorts linear features and ratios, while
       the indicator preserves the strong lower-risk signal (5.38% vs 8.66% default).
       Preserves existing DAYS_EMPLOYED_ANOM == 1 flags so clean() is idempotent.
    2. CODE_GENDER == "XNA" -> NaN.
       Reason: "XNA" denotes missing gender (2 train rows) rather than a valid group;
       ORGANIZATION_TYPE == "XNA" is intentionally kept as a normal category.
    3. OWN_CAR_AGE < 0 or OWN_CAR_AGE > (-DAYS_BIRTH / 365.25) -> NaN.
       Reason: A vehicle age exceeding the applicant's lifetime (3,190 train rows)
       is physically impossible and reflects data-entry errors.
    4. Stateless domain-bounds checks -> NaN (future DAYS_* > 0, DAYS_BIRTH >= 0,
       non-positive AMT_* <= 0, CNT_CHILDREN < 0, CNT_FAM_MEMBERS <= 0, and
       EXT_SOURCE_{1,2,3} outside [0, 1]).
       Reason: Fails safe on impossible physical values without data-derived clipping.

    Set log_counts=True only when running on training data to avoid logging test counts.
    """
    out = df.copy()
    masks = _compute_rule_masks(out)

    # Rule 1: Replace DAYS_EMPLOYED sentinel and maintain idempotent DAYS_EMPLOYED_ANOM flag
    if "DAYS_EMPLOYED" in out.columns:
        sent_mask = masks["days_employed_sentinel"]
        anom_flag = sent_mask.copy()
        if "DAYS_EMPLOYED_ANOM" in out.columns:
            anom_flag = anom_flag | (out["DAYS_EMPLOYED_ANOM"] == 1).fillna(False)
        out["DAYS_EMPLOYED_ANOM"] = anom_flag.astype("int64")
        if sent_mask.any():
            out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].where(~sent_mask, np.nan)

    # Rule 2: CODE_GENDER == "XNA" -> NaN
    if "CODE_GENDER" in out.columns and masks["code_gender_xna"].any():
        out["CODE_GENDER"] = out["CODE_GENDER"].where(~masks["code_gender_xna"], np.nan)

    # Rule 3: Impossible OWN_CAR_AGE -> NaN
    if "OWN_CAR_AGE" in out.columns and masks["own_car_age_impossible"].any():
        out["OWN_CAR_AGE"] = out["OWN_CAR_AGE"].where(~masks["own_car_age_impossible"], np.nan)

    # Rule 4: Stateless domain-bounds replacements
    bound_col_map = {
        "days_birth_non_negative": "DAYS_BIRTH",
        **{f"{c.lower()}_future": c for c in NON_POSITIVE_DAY_COLS},
        **{f"{c.lower()}_non_positive": c for c in POSITIVE_AMOUNT_COLS},
        "cnt_children_negative": "CNT_CHILDREN",
        "cnt_fam_members_non_positive": "CNT_FAM_MEMBERS",
        **{f"{c.lower()}_out_of_range": c for c in EXT_SOURCE_COLS},
    }
    for rule_name, col in bound_col_map.items():
        if rule_name in masks and masks[rule_name].any():
            out[col] = out[col].where(~masks[rule_name], np.nan)

    if log_counts:
        for rule_name, mask in masks.items():
            logger.info("Rule %-30s affected %d rows", rule_name, int(mask.sum()))

    return out


def make_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the deterministic 85/15 stratified train/test split matching Day 2 EDA."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["TARGET"],
        random_state=random_state,
    )
    return train_df, test_df


def verify_split_matches_day2(
    raw_keys: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> bool:
    """Confirm cleaned split SK_ID_CURR sets match the raw Day 2 split exactly (True/False only)."""
    raw_train_keys, raw_test_keys = make_split(raw_keys)
    train_match = set(train_df["SK_ID_CURR"]) == set(raw_train_keys["SK_ID_CURR"])
    test_match = set(test_df["SK_ID_CURR"]) == set(raw_test_keys["SK_ID_CURR"])
    return bool(train_match and test_match)


def run_pipeline(
    raw_path: Path = DEFAULT_RAW_PATH,
    train_out: Path = DEFAULT_TRAIN_PATH,
    test_out: Path = DEFAULT_TEST_PATH,
) -> dict[str, object]:
    """Execute load -> clean -> split -> parquet export; log only aggregate stats."""
    raw_df = load_raw(raw_path)
    full_shape = raw_df.shape
    full_default_rate = float(raw_df["TARGET"].mean())

    # Capture only keys + target (tiny RAM footprint) to verify Day 2 split alignment
    # and identify train rows for train-only rule-impact logging.
    raw_keys = raw_df[["SK_ID_CURR", "TARGET"]].copy()
    raw_train_keys, _ = make_split(raw_keys)

    audit_cols = [c for c in AUDIT_COLS if c in raw_df.columns]
    train_rule_counts = count_rule_impacts(raw_df.loc[raw_train_keys.index, audit_cols])
    logger.info("Train cleaning rule impacts (n=%d train rows):", len(raw_train_keys))
    for rule_name, cnt in train_rule_counts.items():
        logger.info("  %-30s: %d", rule_name, cnt)

    cleaned_df = clean(raw_df, log_counts=False)
    del raw_df
    gc.collect()

    train_df, test_df = make_split(cleaned_df)
    del cleaned_df
    gc.collect()

    day2_match = verify_split_matches_day2(raw_keys, train_df, test_df)
    del raw_keys, raw_train_keys
    gc.collect()

    train_shape = train_df.shape
    test_shape = test_df.shape
    train_default_rate = float(train_df["TARGET"].mean())
    test_default_rate = float(test_df["TARGET"].mean())

    train_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(train_out, engine="pyarrow", index=False)
    test_df.to_parquet(test_out, engine="pyarrow", index=False)

    # Release test_df immediately so it cannot be touched downstream
    del train_df, test_df
    gc.collect()

    return {
        "full_shape": full_shape,
        "full_default_rate": full_default_rate,
        "train_shape": train_shape,
        "train_default_rate": train_default_rate,
        "test_shape": test_shape,
        "test_default_rate": test_default_rate,
        "day2_split_match": day2_match,
        "train_rule_counts": train_rule_counts,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean application_train.csv and save train/test parquet splits.")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH, help="Input CSV path.")
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_PATH, help="Output train parquet path.")
    parser.add_argument("--test-out", type=Path, default=DEFAULT_TEST_PATH, help="Output test parquet path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = _parse_args(argv)
    summary = run_pipeline(raw_path=args.raw_path, train_out=args.train_out, test_out=args.test_out)

    print(f"Full shape      : {summary['full_shape']} | default rate: {summary['full_default_rate']:.4%}")
    print(f"Train shape     : {summary['train_shape']} | default rate: {summary['train_default_rate']:.4%}")
    print(f"Test shape      : {summary['test_shape']} | default rate: {summary['test_default_rate']:.4%}")
    print(f"Day 2 ID match  : {summary['day2_split_match']}")
    print(f"Saved parquet   : {args.train_out} and {args.test_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
