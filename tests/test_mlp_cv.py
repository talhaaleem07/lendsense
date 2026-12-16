"""Unit tests for Day 9 PyTorch MLP CV pipeline (synthetic data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import make_cv_folds
from src.features import DROP_COLS
from src.mlp_cv import (
    FoldNumericPreprocessor,
    TabularRiskMLP,
    encode_categoricals_with_vocab,
    run_mlp_cv,
    train_mlp_fold,
)
import src.mlp_cv as mlp_mod
from src.xgb_cv import fit_categories, prepare_X_y


def _make_synthetic_tabular_df(n_rows: int = 120) -> pd.DataFrame:
    """Create a deterministic synthetic DataFrame with heavy tails, NaNs, and categoricals."""
    rng = np.random.default_rng(42)
    signal = rng.normal(size=n_rows)
    logits = 1.1 * signal - 1.4
    probs = 1.0 / (1.0 + np.exp(-logits))
    targets = (rng.uniform(size=n_rows) < probs).astype(np.int64)
    targets[:12] = 1
    targets[12:36] = 0

    heavy_pos = np.exp(rng.normal(loc=2.0, scale=2.5, size=n_rows))
    heavy_pos[0] = np.nan
    heavy_pos[5] = np.nan

    heavy_signed = np.linspace(-5.0, 5.0, n_rows)
    heavy_signed[10:12] = -1e5
    heavy_signed[3] = np.nan

    return pd.DataFrame({
        "SK_ID_CURR": np.arange(9000, 9000 + n_rows, dtype=np.int64),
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
        "HEAVY_POS": heavy_pos,
        "HEAVY_SIGNED": heavy_signed,
        "CONST_COL": np.ones(n_rows, dtype=np.float32),
        "ALL_NAN_COL": np.full(n_rows, np.nan, dtype=np.float32),
        "NAME_CONTRACT_TYPE": pd.Series(["Cash loans" if i % 3 else "Revolving loans" for i in range(n_rows)], dtype="str"),
        "OCCUPATION_TYPE": pd.Series(
            [("Core" if i % 4 == 0 else ("Sales" if i % 4 == 1 else None)) for i in range(n_rows)],
            dtype="str",
        ),
    })


def test_preprocessing_stats_computed_from_training_rows_only():
    rng = np.random.default_rng(7)
    train_df = pd.DataFrame({
        "A": np.concatenate([rng.normal(10.0, 2.0, 40), [np.nan, 50.0]]),
        "B": rng.exponential(scale=5.0, size=42) ** 2,
    })
    val_a = pd.DataFrame({
        "A": np.array([10.0, 12.0, np.nan]),
        "B": np.array([1.0, 5.0, 10.0]),
    })
    val_b = pd.DataFrame({
        "A": np.array([-1e9, 1e9, np.nan, np.nan]),
        "B": np.array([0.0, 1e12, np.nan, 5.0]),
    })

    prep_1 = FoldNumericPreprocessor().fit(train_df)
    tr_out_1 = prep_1.transform(train_df)
    _ = prep_1.transform(val_a)

    prep_2 = FoldNumericPreprocessor().fit(train_df)
    tr_out_2 = prep_2.transform(train_df)
    _ = prep_2.transform(val_b)

    assert prep_1.kept_cols_ == prep_2.kept_cols_
    assert prep_1.q_low_ == prep_2.q_low_
    assert prep_1.q_high_ == prep_2.q_high_
    assert prep_1.medians_ == prep_2.medians_
    assert prep_1.log_transforms_ == prep_2.log_transforms_
    assert prep_1.missing_indicator_cols_ == prep_2.missing_indicator_cols_
    assert np.array_equal(prep_1.scaler_mean_, prep_2.scaler_mean_)
    assert np.array_equal(prep_1.scaler_std_, prep_2.scaler_std_)
    assert np.allclose(tr_out_1, tr_out_2)


def test_unseen_categorical_levels_map_to_index_zero_without_error():
    vocab = {
        "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
        "OCCUPATION_TYPE": ["Core", "Sales"],
    }
    df_cat = pd.DataFrame({
        "NAME_CONTRACT_TYPE": pd.Series(["Cash loans", "UNSEEN_TYPE", None, "Revolving loans"], dtype="str"),
        "OCCUPATION_TYPE": pd.Series(["UNSEEN_OCC", "Sales", pd.NA, "Core"], dtype="string"),
    })

    codes, cardinalities = encode_categoricals_with_vocab(df_cat, vocab)
    assert cardinalities == [3, 3]
    assert codes[:, 0].tolist() == [1, 0, 0, 2]
    assert codes[:, 1].tolist() == [0, 2, 0, 1]

    # Verify TabularRiskMLP accepts index 0 without IndexError
    import torch

    model = TabularRiskMLP(num_numeric_features=4, cat_cardinalities=cardinalities, hidden_dims=(16, 8, 4))
    model.eval()
    x_num = torch.zeros((4, 4), dtype=torch.float32)
    x_cat = torch.from_numpy(codes).long()
    with torch.no_grad():
        logits = model(x_num, x_cat)
    assert logits.shape == (4,)
    assert torch.all(torch.isfinite(logits))


def test_no_nan_or_inf_after_preprocessing_with_nans_and_heavy_tails():
    df = _make_synthetic_tabular_df(100)
    X, _, num_cols, _ = prepare_X_y(df, inplace=False)
    for col in DROP_COLS:
        assert col not in X.columns

    prep = FoldNumericPreprocessor()
    out_tr = prep.fit_transform(X[num_cols].iloc[:70])
    out_val = prep.transform(X[num_cols].iloc[70:])

    assert "CONST_COL" in prep.dropped_constant_cols_
    assert "ALL_NAN_COL" in prep.dropped_constant_cols_
    assert "CONST_COL" not in prep.kept_cols_
    assert "ALL_NAN_COL" not in prep.kept_cols_
    assert prep.log_transforms_["HEAVY_POS"] == "log1p"
    assert prep.log_transforms_["HEAVY_SIGNED"] == "signed_log"
    assert "HEAVY_POS" in prep.missing_indicator_cols_
    assert "HEAVY_SIGNED" in prep.missing_indicator_cols_

    for arr in (out_tr, out_val):
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= -10.0) & (arr <= 10.0))


def test_two_epoch_forward_backward_pass_returns_valid_probabilities():
    rng = np.random.default_rng(42)
    n_tr, n_es = 64, 24
    X_num_tr = rng.normal(size=(n_tr, 6)).astype(np.float32)
    X_cat_tr = rng.integers(0, 3, size=(n_tr, 2), dtype=np.int16)
    y_tr = rng.integers(0, 2, size=n_tr, dtype=np.int64)
    y_tr[:10] = 1
    y_tr[10:25] = 0

    X_num_es = rng.normal(size=(n_es, 6)).astype(np.float32)
    X_cat_es = rng.integers(0, 3, size=(n_es, 2), dtype=np.int16)
    y_es = rng.integers(0, 2, size=n_es, dtype=np.int64)
    y_es[:4] = 1
    y_es[4:12] = 0

    model, info = train_mlp_fold(
        X_num_tr,
        X_cat_tr,
        y_tr,
        X_num_es,
        X_cat_es,
        y_es,
        cat_cardinalities=[3, 3],
        hidden_dims=(32, 16, 8),
        dropouts=(0.1, 0.1, 0.1),
        batch_size=16,
        max_epochs=2,
        early_stopping_patience=5,
        seed=42,
    )
    assert info["n_epochs_ran"] == 2
    assert 1 <= int(info["best_epoch"]) <= 2  # type: ignore[arg-type]

    probs = mlp_mod._predict_in_batches(model, X_num_es, X_cat_es)
    assert probs.shape == (n_es,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_inner_early_stopping_split_never_overlaps_outer_validation(monkeypatch, tmp_path: Path):
    df = _make_synthetic_tabular_df(120)
    X, y, _, cat_cols = prepare_X_y(df, inplace=False)
    # Positional index tracker (not SK_ID_CURR) to verify zero overlap across splits
    X["ROW_POS_TAG"] = np.arange(len(X), dtype=np.float32)
    fold_ids = make_cv_folds(X, y, n_splits=3, seed=42)

    fit_seen_tags: list[set[int]] = []
    orig_fit = FoldNumericPreprocessor.fit

    def spy_prep_fit(self, X_num):
        fit_seen_tags.append(set(X_num["ROW_POS_TAG"].astype(int).tolist()))
        return orig_fit(self, X_num)

    es_seen_tags: list[tuple[set[int], set[int]]] = []
    orig_train = mlp_mod.train_mlp_fold

    def spy_train(X_num_tr, X_cat_tr, y_tr, X_num_es, X_cat_es, y_es, *args, **kwargs):
        # First numeric feature before scaling is not raw tag; check index count match + monkeypatched split
        es_seen_tags.append((set(range(len(X_num_tr))), set(range(len(X_num_es)))))
        return orig_train(X_num_tr, X_cat_tr, y_tr, X_num_es, X_cat_es, y_es, *args, **kwargs)

    inner_splits_seen: list[tuple[int, set[int], set[int]]] = []
    orig_split = mlp_mod.make_inner_early_stopping_split

    def spy_split(outer_train_idx, y_arr, **kwargs):
        tr_idx, es_idx = orig_split(outer_train_idx, y_arr, **kwargs)
        inner_splits_seen.append((len(outer_train_idx), set(tr_idx.tolist()), set(es_idx.tolist())))
        return tr_idx, es_idx

    monkeypatch.setattr(FoldNumericPreprocessor, "fit", spy_prep_fit)
    monkeypatch.setattr(mlp_mod, "train_mlp_fold", spy_train)
    monkeypatch.setattr(mlp_mod, "make_inner_early_stopping_split", spy_split)

    summary = run_mlp_cv(
        categories_path=None,
        checkpoint_dir=tmp_path,
        oof_out=tmp_path / "oof_mlp.npy",
        summary_out=tmp_path / "mlp_summary.json",
        xgb_tuned_summary_path=tmp_path / "missing_xgb_tuned.json",
        xgb_day7_summary_path=tmp_path / "missing_xgb_day7.json",
        logreg_summary_path=tmp_path / "missing_logreg.json",
        oof_xgb_tuned_path=tmp_path / "missing_oof.npy",
        mlruns_dir=None,
        hidden_dims=(32, 16, 8),
        dropouts=(0.1, 0.1, 0.1),
        batch_size=16,
        max_epochs=2,
        early_stopping_patience=5,
        leakage_auc_threshold=None,
        X_y_folds=(X, y, fold_ids),
    )

    assert len(fit_seen_tags) == 3
    assert len(inner_splits_seen) == 3
    for fold_idx in range(3):
        outer_val_set = set(np.flatnonzero(fold_ids == fold_idx).tolist())
        outer_train_set = set(np.flatnonzero(fold_ids != fold_idx).tolist())
        _, tr_set, es_set = inner_splits_seen[fold_idx]
        assert tr_set.isdisjoint(outer_val_set)
        assert es_set.isdisjoint(outer_val_set)
        assert tr_set.isdisjoint(es_set)
        assert (tr_set | es_set) == outer_train_set
        assert fit_seen_tags[fold_idx] == tr_set
    assert summary["n_splits"] == 3


def test_resume_logic_skips_completed_fold_checkpoints(monkeypatch, tmp_path: Path):
    df = _make_synthetic_tabular_df(120)
    X, y, _, _ = prepare_X_y(df, inplace=False)
    fold_ids = make_cv_folds(X, y, n_splits=3, seed=42)

    # First run builds all 3 checkpoints
    run_mlp_cv(
        categories_path=None,
        checkpoint_dir=tmp_path,
        oof_out=tmp_path / "oof_mlp.npy",
        summary_out=tmp_path / "mlp_summary.json",
        xgb_tuned_summary_path=tmp_path / "missing_xgb_tuned.json",
        xgb_day7_summary_path=tmp_path / "missing_xgb_day7.json",
        logreg_summary_path=tmp_path / "missing_logreg.json",
        oof_xgb_tuned_path=tmp_path / "missing_oof.npy",
        mlruns_dir=None,
        hidden_dims=(32, 16, 8),
        dropouts=(0.1, 0.1, 0.1),
        batch_size=16,
        max_epochs=2,
        early_stopping_patience=5,
        leakage_auc_threshold=None,
        X_y_folds=(X, y, fold_ids),
    )
    oof_first = np.load(tmp_path / "oof_mlp.npy")
    assert (tmp_path / "mlp_fold_0.npz").exists()
    assert (tmp_path / "mlp_fold_1.npz").exists()
    assert (tmp_path / "mlp_fold_2.npz").exists()

    # Remove fold 2 checkpoint and oof_mlp.npy, then resume -> only fold 2 should train
    (tmp_path / "mlp_fold_2.npz").unlink()
    (tmp_path / "oof_mlp.npy").unlink()

    trained_folds: list[int] = []
    orig_fold_fn = mlp_mod.run_single_mlp_fold

    def spy_fold(X_num_df, X_cat_codes, cat_cardinalities, y_arr, fold_arr, fold_idx, **kwargs):
        trained_folds.append(int(fold_idx))
        return orig_fold_fn(X_num_df, X_cat_codes, cat_cardinalities, y_arr, fold_arr, fold_idx, **kwargs)

    monkeypatch.setattr(mlp_mod, "run_single_mlp_fold", spy_fold)

    resumed_summary = run_mlp_cv(
        categories_path=None,
        checkpoint_dir=tmp_path,
        oof_out=tmp_path / "oof_mlp.npy",
        summary_out=tmp_path / "mlp_summary.json",
        xgb_tuned_summary_path=tmp_path / "missing_xgb_tuned.json",
        xgb_day7_summary_path=tmp_path / "missing_xgb_day7.json",
        logreg_summary_path=tmp_path / "missing_logreg.json",
        oof_xgb_tuned_path=tmp_path / "missing_oof.npy",
        mlruns_dir=None,
        hidden_dims=(32, 16, 8),
        dropouts=(0.1, 0.1, 0.1),
        batch_size=16,
        max_epochs=2,
        early_stopping_patience=5,
        leakage_auc_threshold=None,
        X_y_folds=(X, y, fold_ids),
    )

    assert trained_folds == [2]
    assert resumed_summary["resumed_folds"] == [0, 1]
    oof_resumed = np.load(tmp_path / "oof_mlp.npy")
    assert np.allclose(oof_first, oof_resumed)
