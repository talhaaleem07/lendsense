"""Reproducible CLI to build cached auxiliary features and assemble train/test parquet tables.

Run with:
    python -m src.build_features

Leakage & hold-out policy:
- All auxiliary aggregations are strictly stateless, per-applicant summaries.
- data/test.parquet is loaded solely to pass through the identical build_feature_table()
  transform and write data/features_test.parquet; zero statistics, coverages, or
  target metrics are ever computed or printed from the held-out partition.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import pandas as pd

from src.data import DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH
from src.features import (
    DEFAULT_BUREAU_BALANCE_PATH,
    DEFAULT_BUREAU_OUT_PATH,
    DEFAULT_BUREAU_PATH,
    DEFAULT_CC_OUT_PATH,
    DEFAULT_CC_PATH,
    DEFAULT_FEATURES_TEST_PATH,
    DEFAULT_FEATURES_TRAIN_PATH,
    DEFAULT_INSTALLMENTS_OUT_PATH,
    DEFAULT_INSTALLMENTS_PATH,
    DEFAULT_POS_OUT_PATH,
    DEFAULT_POS_PATH,
    DEFAULT_PREVIOUS_OUT_PATH,
    DEFAULT_PREVIOUS_PATH,
    _get_peak_rss_mb,
    build_bureau_balance_agg,
    build_bureau_features,
    build_cc_features,
    build_feature_table,
    build_installments_features,
    build_pos_features,
    build_previous_features,
)


def build_all_features(
    *,
    train_in: Path = DEFAULT_TRAIN_PATH,
    test_in: Path = DEFAULT_TEST_PATH,
    train_out: Path = DEFAULT_FEATURES_TRAIN_PATH,
    test_out: Path = DEFAULT_FEATURES_TEST_PATH,
    chunksize: int = 2_000_000,
) -> dict[str, object]:
    """Build cached aggregate parquet tables and assemble features_train / features_test."""
    t_start = time.perf_counter()

    # 1. Build and cache per-applicant aggregate tables one at a time (low peak RAM)
    bb_agg = build_bureau_balance_agg(DEFAULT_BUREAU_BALANCE_PATH, chunksize=chunksize)
    bu_df = build_bureau_features(DEFAULT_BUREAU_PATH, bb_agg)
    del bb_agg
    gc.collect()
    DEFAULT_BUREAU_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bu_df.to_parquet(DEFAULT_BUREAU_OUT_PATH, engine="pyarrow", index=False)
    bu_rows = int(len(bu_df))
    del bu_df
    gc.collect()

    pa_df = build_previous_features(DEFAULT_PREVIOUS_PATH, chunksize=chunksize)
    pa_df.to_parquet(DEFAULT_PREVIOUS_OUT_PATH, engine="pyarrow", index=False)
    pa_rows = int(len(pa_df))
    del pa_df
    gc.collect()

    ins_df = build_installments_features(DEFAULT_INSTALLMENTS_PATH, chunksize=chunksize)
    ins_df.to_parquet(DEFAULT_INSTALLMENTS_OUT_PATH, engine="pyarrow", index=False)
    ins_rows = int(len(ins_df))
    del ins_df
    gc.collect()

    pos_df = build_pos_features(DEFAULT_POS_PATH, chunksize=chunksize)
    pos_df.to_parquet(DEFAULT_POS_OUT_PATH, engine="pyarrow", index=False)
    pos_rows = int(len(pos_df))
    del pos_df
    gc.collect()

    cc_df = build_cc_features(DEFAULT_CC_PATH, chunksize=chunksize)
    cc_df.to_parquet(DEFAULT_CC_OUT_PATH, engine="pyarrow", index=False)
    cc_rows = int(len(cc_df))
    del cc_df
    gc.collect()

    # 2. Assemble training feature table and measure train-only coverage & feature counts
    train_raw = pd.read_parquet(train_in)
    train_feat = build_feature_table(train_raw)
    del train_raw
    gc.collect()

    train_shape = tuple(int(v) for v in train_feat.shape)
    prefix_counts = {
        "BU": sum(1 for c in train_feat.columns if c.startswith("BU_")),
        "PA": sum(1 for c in train_feat.columns if c.startswith("PA_") or c == "HAS_PA"),
        "INS": sum(1 for c in train_feat.columns if c.startswith("INS_") or c == "HAS_INS"),
        "POS": sum(1 for c in train_feat.columns if c.startswith("POS_") or c == "HAS_POS"),
        "CC": sum(1 for c in train_feat.columns if c.startswith("CC_") or c == "HAS_CC"),
    }
    train_coverage = {
        "BU_HAS_BUREAU": float(train_feat["BU_HAS_BUREAU"].mean()),
        "HAS_PA": float(train_feat["HAS_PA"].mean()),
        "HAS_INS": float(train_feat["HAS_INS"].mean()),
        "HAS_POS": float(train_feat["HAS_POS"].mean()),
        "HAS_CC": float(train_feat["HAS_CC"].mean()),
    }
    train_out.parent.mkdir(parents=True, exist_ok=True)
    train_feat.to_parquet(train_out, engine="pyarrow", index=False)
    del train_feat
    gc.collect()

    # 3. Assemble held-out feature table using identical stateless pipeline (shape ONLY)
    test_raw = pd.read_parquet(test_in)
    test_feat = build_feature_table(test_raw)
    del test_raw
    gc.collect()

    test_shape = tuple(int(v) for v in test_feat.shape)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    test_feat.to_parquet(test_out, engine="pyarrow", index=False)
    del test_feat
    gc.collect()

    elapsed_s = float(time.perf_counter() - t_start)
    peak_rss_mb = _get_peak_rss_mb()

    return {
        "cache_applicants": {
            "bureau": bu_rows,
            "previous": pa_rows,
            "installments": ins_rows,
            "pos_cash": pos_rows,
            "credit_card": cc_rows,
        },
        "train_shape": train_shape,
        "test_shape": test_shape,
        "prefix_counts": prefix_counts,
        "train_coverage": train_coverage,
        "elapsed_s": round(elapsed_s, 2),
        "peak_rss_mb": round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cached aggregate tables and full train/test feature parquets.")
    parser.add_argument("--train-in", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-in", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_FEATURES_TRAIN_PATH)
    parser.add_argument("--test-out", type=Path, default=DEFAULT_FEATURES_TEST_PATH)
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    stats = build_all_features(
        train_in=args.train_in,
        test_in=args.test_in,
        train_out=args.train_out,
        test_out=args.test_out,
        chunksize=args.chunksize,
    )

    print("=== Day 6 Full Feature Table Build ===")
    print(f"Cached applicants : {stats['cache_applicants']}")
    print(f"features_train    : {stats['train_shape']} -> {args.train_out}")
    print(f"features_test     : {stats['test_shape']} -> {args.test_out}")
    print(f"Feature counts    : {stats['prefix_counts']} (Day 6 new = {sum(v for k, v in stats['prefix_counts'].items() if k != 'BU')})")
    print("Train coverage    :")
    for key, val in stats["train_coverage"].items():  # type: ignore[union-attr]
        print(f"  {key:15s}: {val:.2%}")
    print(f"Total runtime     : {stats['elapsed_s']:.1f}s")
    if stats["peak_rss_mb"] is not None:
        print(f"Peak process RSS  : {stats['peak_rss_mb']:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
