"""Unit tests for Day 7 XGBoost CV pipeline (synthetic data only)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.baseline import make_cv_folds
from src.features import DROP_COLS
from src.xgb_cv import (
    apply_categories,
    detect_categorical_columns,
    evaluate_xgb_cv,
    fit_categories,
    load_categories,
    make_inner_early_stopping_split,
    prepare_X_y,
    run_xgb_cv,
    save_categories,
)


def _make_synthetic_frame(n_rows: int = 150) -> pd.DataFrame:
    """Create a small deterministic synthetic DataFrame resembling features_train."""
    rng = np.random.default_rng(42)
    signal = rng.normal(size=n_rows)
    logits = 1.2 * signal - 1.5
    probs = 1.0 / (1.0 + np.exp(-logits))
    targets = (rng.uniform(size=n_rows) < probs).astype(np.int64)
    # Guarantee both classes have enough rows for stratified splits
    targets[:15] = 1
    targets[15:45] = 0

    cat_a = np.where(np.arange(n_rows) % 3 == 0, "Cash loans", "Revolving loans")
    cat_b = pd.Series(
        [("Core" if i % 4 == 0 else ("Sales" if i % 4 == 1 else None)) for i in range(n_rows)],
        dtype="str",
    )

    return pd.DataFrame({
        "SK_ID_CURR": np.arange(1000, 1000 + n_rows, dtype=np.int64),
        "TARGET": targets,
        "CODE_GENDER": pd.Series(["F" if i % 2 == 0 else "M" for i in range(n_rows)], dtype="str"),
        "DAYS_BIRTH": -rng.integers(8000, 22000, size=n_rows),
        "NAME_FAMILY_STATUS": pd.Series(["Married" if i % 2 else "Single" for i in range(n_rows)], dtype="str"),
        "NAME_EDUCATION_TYPE": pd.Series(["Higher education" if i % 2 else "Secondary" for i in range(n_rows)], dtype="str"),
        "CNT_CHILDREN": rng.integers(0, 3, size=n_rows),
        "AMT_INCOME_TOTAL": rng.uniform(40_000.0, 250_000.0, size=n_rows),
        "AMT_CREDIT": rng.uniform(80_000.0, 700_000.0, size=n_rows),
        "AMT_ANNUITY": rng.uniform(5_000.0, 35_000.0, size=n_rows),
        "EXT_SOURCE_2": np.clip(0.5 + 0.15 * signal, 0.01, 0.99),
        "EXT_SOURCE_3": np.clip(0.5 + 0.10 * signal + rng.normal(0, 0.05, size=n_rows), 0.01, 0.99),
        "NAME_CONTRACT_TYPE": pd.Series(cat_a, dtype="str"),
        "OCCUPATION_TYPE": cat_b,
    })


def test_categorical_converter_maps_unseen_to_nan_and_keeps_vocab(tmp_path: Path):
    train_df = pd.DataFrame({
        "STR_COL": pd.Series(["Alpha", "Beta", None, "Alpha"], dtype="str"),
        "OBJ_COL": pd.Series(["X", "Y", "X", None], dtype="object"),
        "STRG_COL": pd.Series(["Low", "High", "Low", pd.NA], dtype="string"),
        "NUM_COL": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
    })

    detected = detect_categorical_columns(train_df)
    assert set(detected) == {"STR_COL", "OBJ_COL", "STRG_COL"}

    cats_map = fit_categories(train_df, detected)
    assert cats_map == {
        "STR_COL": ["Alpha", "Beta"],
        "OBJ_COL": ["X", "Y"],
        "STRG_COL": ["High", "Low"],
    }

    vocab_path = tmp_path / "categories.json"
    save_categories(cats_map, vocab_path)
    loaded_map = load_categories(vocab_path)
    assert loaded_map == cats_map

    test_df = pd.DataFrame({
        "STR_COL": pd.Series(["Beta", "UNSEEN_1", None, "Alpha"], dtype="str"),
        "OBJ_COL": pd.Series(["UNSEEN_2", "Y", None, "X"], dtype="object"),
        "STRG_COL": pd.Series(["High", "UNSEEN_3", pd.NA, "Low"], dtype="string"),
        "NUM_COL": np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32),
    })

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mapped = apply_categories(test_df, loaded_map, inplace=False)

    # Original test_df should remain untouched when inplace=False
    assert str(test_df["STR_COL"].dtype) == "str"

    for col, expected_cats in loaded_map.items():
        assert isinstance(mapped[col].dtype, pd.CategoricalDtype)
        assert mapped[col].cat.categories.tolist() == expected_cats

    assert mapped["STR_COL"].iloc[0] == "Beta"
    assert pd.isna(mapped["STR_COL"].iloc[1])
    assert pd.isna(mapped["STR_COL"].iloc[2])
    assert mapped["STR_COL"].iloc[3] == "Alpha"

    assert pd.isna(mapped["OBJ_COL"].iloc[0])
    assert mapped["OBJ_COL"].iloc[1] == "Y"
    assert pd.isna(mapped["OBJ_COL"].iloc[2])
    assert mapped["OBJ_COL"].iloc[3] == "X"

    assert mapped["STRG_COL"].iloc[0] == "High"
    assert pd.isna(mapped["STRG_COL"].iloc[1])
    assert pd.isna(mapped["STRG_COL"].iloc[2])
    assert mapped["STRG_COL"].iloc[3] == "Low"


def test_drop_cols_never_reach_model_matrix():
    df = _make_synthetic_frame(60)
    X, y, num_cols, cat_cols = prepare_X_y(df, inplace=False)

    for col in DROP_COLS:
        assert col not in X.columns
    assert "TARGET" not in X.columns
    assert len(X) == len(y) == 60
    assert set(cat_cols) == {"NAME_CONTRACT_TYPE", "OCCUPATION_TYPE"}
    assert all(X[c].dtype == np.float32 for c in num_cols)

    cats_map = fit_categories(X, cat_cols)
    for col in DROP_COLS:
        assert col not in cats_map

    # Direct guard in evaluate_xgb_cv also rejects any DROP_COLS column
    bad_X = X.copy()
    bad_X["DAYS_BIRTH"] = np.float32(-10000.0)
    fold_ids = make_cv_folds(X, y, n_splits=3, seed=42)
    with pytest.raises(AssertionError, match="Forbidden columns"):
        evaluate_xgb_cv(bad_X, y, fold_ids, leakage_auc_threshold=None)


def test_tiny_3fold_cv_returns_valid_oof_predictions():
    df = _make_synthetic_frame(150)
    X, y, _, cat_cols = prepare_X_y(df, inplace=False)
    cats_map = fit_categories(X, cat_cols)
    X = apply_categories(X, cats_map, inplace=True)
    fold_ids = make_cv_folds(X, y, n_splits=3, seed=42)

    res = evaluate_xgb_cv(
        X,
        y,
        fold_ids,
        xgb_params={
            "n_estimators": 30,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_child_weight": 2,
            "early_stopping_rounds": 8,
        },
        leakage_auc_threshold=None,
    )

    oof = res["oof_preds"]
    assert isinstance(oof, np.ndarray)
    assert oof.shape == (len(df),)
    assert np.all(np.isfinite(oof))
    assert np.all((oof >= 0.0) & (oof <= 1.0))
    assert len(res["fold_metrics"]) == 3
    assert len(res["best_iterations"]) == 3
    assert all(b >= 0 for b in res["best_iterations"])

    gain_sum = sum(float(r["gain_share"]) for r in res["importance_records"])
    total_gain_sum = sum(float(r["total_gain_share"]) for r in res["importance_records"])
    assert np.isclose(gain_sum, 1.0, atol=1e-6) or gain_sum == 0.0
    assert np.isclose(total_gain_sum, 1.0, atol=1e-6) or total_gain_sum == 0.0


def test_inner_early_stopping_split_never_overlaps_outer_validation(monkeypatch):
    df = _make_synthetic_frame(150)
    X, y, _, cat_cols = prepare_X_y(df, inplace=False)
    # Positional tag feature (not SK_ID_CURR) solely to trace row indices passed to XGBClassifier.fit
    X["ROW_POS_TAG"] = np.arange(len(X), dtype=np.float32)
    cats_map = fit_categories(X, cat_cols)
    X = apply_categories(X, cats_map, inplace=True)
    fold_ids = make_cv_folds(X, y, n_splits=3, seed=42)

    # 1. Verify helper split invariants on every fold
    for fold_idx in range(3):
        outer_val = np.flatnonzero(fold_ids == fold_idx)
        outer_train = np.flatnonzero(fold_ids != fold_idx)
        inner_tr, inner_es = make_inner_early_stopping_split(outer_train, y, es_size=0.10, random_state=42)

        assert set(inner_tr).isdisjoint(set(outer_val))
        assert set(inner_es).isdisjoint(set(outer_val))
        assert set(inner_tr).isdisjoint(set(inner_es))
        assert set(inner_tr) | set(inner_es) == set(outer_train)

    # 2. Verify inside evaluate_xgb_cv that fit() and eval_set never receive outer_val indices
    observed_splits: list[tuple[set[int], set[int]]] = []
    orig_fit = xgb.XGBClassifier.fit

    def spy_fit(self, X_tr, y_tr, *args, eval_set=None, **kwargs):
        tr_tags = set(X_tr["ROW_POS_TAG"].astype(int).tolist())
        es_tags = set()
        if eval_set:
            for X_e, _ in eval_set:
                es_tags.update(X_e["ROW_POS_TAG"].astype(int).tolist())
        observed_splits.append((tr_tags, es_tags))
        return orig_fit(self, X_tr, y_tr, *args, eval_set=eval_set, **kwargs)

    monkeypatch.setattr(xgb.XGBClassifier, "fit", spy_fit)

    evaluate_xgb_cv(
        X,
        y,
        fold_ids,
        xgb_params={
            "n_estimators": 15,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_child_weight": 2,
            "early_stopping_rounds": 5,
        },
        leakage_auc_threshold=None,
    )

    assert len(observed_splits) == 3
    for fold_idx, (tr_tags, es_tags) in enumerate(observed_splits):
        outer_val_tags = set(np.flatnonzero(fold_ids == fold_idx).tolist())
        outer_train_tags = set(np.flatnonzero(fold_ids != fold_idx).tolist())
        assert tr_tags.isdisjoint(outer_val_tags)
        assert es_tags.isdisjoint(outer_val_tags)
        assert tr_tags.isdisjoint(es_tags)
        assert (tr_tags | es_tags) == outer_train_tags


def test_run_xgb_cv_end_to_end_synthetic_artifacts(tmp_path: Path):
    df = _make_synthetic_frame(150)
    feat_path = tmp_path / "features_train.parquet"
    df.to_parquet(feat_path, index=False)

    fold_ids = make_cv_folds(df, df["TARGET"], n_splits=3, seed=42)
    folds_path = tmp_path / "cv_folds.npy"
    np.save(folds_path, fold_ids)

    lr_summary = {
        "best_metrics": {
            "cv_roc_auc_mean": 0.65,
            "cv_roc_auc_std": 0.02,
            "cv_pr_auc_mean": 0.30,
            "cv_pr_auc_std": 0.02,
            "fold_metrics": [
                {"fold": 0, "roc_auc": 0.64, "pr_auc": 0.29},
                {"fold": 1, "roc_auc": 0.65, "pr_auc": 0.30},
                {"fold": 2, "roc_auc": 0.66, "pr_auc": 0.31},
            ],
        }
    }
    lr_path = tmp_path / "logreg_full_summary.json"
    lr_path.write_text(json.dumps(lr_summary), encoding="utf-8")

    summary = run_xgb_cv(
        features_train_path=feat_path,
        folds_path=folds_path,
        logreg_summary_path=lr_path,
        categories_out=tmp_path / "categories.json",
        oof_out=tmp_path / "oof_xgb.npy",
        importance_out=tmp_path / "xgb_importance.json",
        summary_out=tmp_path / "xgb_summary.json",
        plot_out=tmp_path / "xgb_feature_importance.png",
        mlruns_dir=tmp_path / "mlruns",
        xgb_params={
            "n_estimators": 20,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_child_weight": 2,
            "early_stopping_rounds": 5,
        },
        leakage_auc_threshold=None,
    )

    oof = np.load(tmp_path / "oof_xgb.npy")
    assert oof.shape == (150,)
    assert np.all(np.isfinite(oof))
    assert np.all((oof >= 0.0) & (oof <= 1.0))

    cats = load_categories(tmp_path / "categories.json")
    assert set(cats.keys()) == {"NAME_CONTRACT_TYPE", "OCCUPATION_TYPE"}
    assert (tmp_path / "xgb_importance.json").exists()
    assert (tmp_path / "xgb_summary.json").exists()
    assert (tmp_path / "xgb_feature_importance.png").exists()
    assert (tmp_path / "mlruns").exists()
    assert summary["n_raw_features"] == 10
    assert len(summary["paired_comparison_vs_logreg"]["per_fold"]) == 3
