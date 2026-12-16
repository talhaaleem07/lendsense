"""Unit tests for Day 8 Optuna tuning and honest evaluation (synthetic data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from src.baseline import make_cv_folds
from src.tune_xgb import (
    DAY7_SEARCH_SPACE_PARAMS,
    HOLDOUT_FOLDS,
    SEARCH_SPACE_BOUNDS,
    TUNING_FOLDS,
    load_best_params,
    make_objective,
    run_tuning_study,
    sample_xgb_params,
    save_best_params,
)
from src.xgb_cv import apply_categories, fit_categories, prepare_X_y


def _make_synthetic_prepared_5fold(n_rows: int = 200):
    """Build synthetic 5-fold feature matrix (X, y, fold_ids) with a row-fold tracker."""
    rng = np.random.default_rng(42)
    signal = rng.normal(size=n_rows)
    logits = 1.1 * signal - 1.4
    probs = 1.0 / (1.0 + np.exp(-logits))
    targets = (rng.uniform(size=n_rows) < probs).astype(np.int64)
    targets[:20] = 1
    targets[20:60] = 0

    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(5000, 5000 + n_rows, dtype=np.int64),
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
        "NAME_CONTRACT_TYPE": pd.Series(["Cash loans" if i % 3 else "Revolving loans" for i in range(n_rows)], dtype="str"),
    })
    X, y, _, cat_cols = prepare_X_y(df, inplace=False)
    cats_map = fit_categories(X, cat_cols)
    X = apply_categories(X, cats_map, inplace=True)
    fold_ids = make_cv_folds(X, y, n_splits=5, seed=42)
    return X, y, fold_ids


def test_search_space_and_objective_return_params_in_stated_ranges():
    X, y, fold_ids = _make_synthetic_prepared_5fold(180)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.enqueue_trial(DAY7_SEARCH_SPACE_PARAMS, user_attrs={"is_day7_baseline": True})

    objective = make_objective(
        X,
        y,
        fold_ids,
        fast_lr=0.1,
        fast_n_estimators=15,
        fast_early_stopping=5,
        leakage_auc_threshold=None,
        mlruns_dir=None,
    )
    study.optimize(objective, n_trials=4, n_jobs=1)

    assert len(study.trials) == 4
    for t in study.trials:
        assert t.state == optuna.trial.TrialState.COMPLETE
        assert 0.0 <= float(t.value) <= 1.0  # type: ignore[arg-type]
        assert isinstance(t.params["max_depth"], int)
        for name, (lo, hi) in SEARCH_SPACE_BOUNDS.items():
            val = float(t.params[name])
            assert lo <= val <= hi, f"{name}={val} outside [{lo}, {hi}]"

    # Also verify sample_xgb_params directly via FixedTrial bounds
    fixed = optuna.trial.FixedTrial({
        "max_depth": 3,
        "min_child_weight": 5.0,
        "subsample": 0.6,
        "colsample_bytree": 0.3,
        "reg_lambda": 50.0,
    })
    sampled = sample_xgb_params(fixed)
    assert sampled["max_depth"] == 3
    assert sampled["reg_lambda"] == 50.0


def test_tuning_objective_uses_only_folds_0_to_2_and_never_validates_folds_3_or_4(monkeypatch):
    X, y, fold_ids = _make_synthetic_prepared_5fold(180)
    # Track exact outer validation rows passed to predict_proba and fit_predict_xgb_fold
    X["SYN_FOLD_TRACKER"] = fold_ids.astype(np.float32)

    evaluated_folds: list[int] = []
    seen_val_fold_ids: set[int] = set()
    orig_predict_proba = xgb.XGBClassifier.predict_proba

    def spy_predict_proba(self, X_val, *args, **kwargs):
        seen_val_fold_ids.update(X_val["SYN_FOLD_TRACKER"].astype(int).tolist())
        return orig_predict_proba(self, X_val, *args, **kwargs)

    import src.tune_xgb as tune_mod

    orig_fold_fn = tune_mod.fit_predict_xgb_fold

    def spy_fold_fn(X_in, y_in, fold_arr, fold_idx, *args, **kwargs):
        evaluated_folds.append(int(fold_idx))
        return orig_fold_fn(X_in, y_in, fold_arr, fold_idx, *args, **kwargs)

    monkeypatch.setattr(xgb.XGBClassifier, "predict_proba", spy_predict_proba)
    monkeypatch.setattr(tune_mod, "fit_predict_xgb_fold", spy_fold_fn)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    objective = make_objective(
        X,
        y,
        fold_ids,
        fast_lr=0.1,
        fast_n_estimators=12,
        fast_early_stopping=4,
        leakage_auc_threshold=None,
        mlruns_dir=None,
    )
    study.optimize(objective, n_trials=2, n_jobs=1)

    assert evaluated_folds == [0, 1, 2, 0, 1, 2]
    assert seen_val_fold_ids == set(TUNING_FOLDS)
    assert seen_val_fold_ids.isdisjoint(set(HOLDOUT_FOLDS))


def test_sqlite_study_enqueues_day7_once_and_resumes_trial_count(tmp_path: Path):
    X, y, fold_ids = _make_synthetic_prepared_5fold(160)
    db_path = tmp_path / "optuna_day8.db"
    trials_csv = tmp_path / "optuna_trials.csv"
    best_json = tmp_path / "best_params.json"
    hist_png = tmp_path / "optuna_history.png"
    imp_png = tmp_path / "optuna_importance.png"

    first_run = run_tuning_study(
        db_path=db_path,
        trials_csv=trials_csv,
        best_params_out=best_json,
        history_plot_out=hist_png,
        importance_plot_out=imp_png,
        mlruns_dir=None,
        study_name="test_resume_study",
        n_trials=2,
        timeout_hours=0.2,
        n_startup_trials=8,
        fast_lr=0.1,
        fast_n_estimators=12,
        fast_early_stopping=4,
        leakage_auc_threshold=None,
        X_y_folds=(X, y, fold_ids),
    )
    assert first_run["study_summary"]["n_trials_total"] == 2  # type: ignore[index]
    assert first_run["day7_baseline_trial_number"] == 0

    second_run = run_tuning_study(
        db_path=db_path,
        trials_csv=trials_csv,
        best_params_out=best_json,
        history_plot_out=hist_png,
        importance_plot_out=imp_png,
        mlruns_dir=None,
        study_name="test_resume_study",
        n_trials=4,
        timeout_hours=0.2,
        n_startup_trials=8,
        fast_lr=0.1,
        fast_n_estimators=12,
        fast_early_stopping=4,
        leakage_auc_threshold=None,
        X_y_folds=(X, y, fold_ids),
    )
    assert second_run["study_summary"]["n_trials_total"] == 4  # type: ignore[index]
    assert second_run["study_summary"]["n_complete"] == 4  # type: ignore[index]

    storage_url = f"sqlite:///{db_path.resolve().as_posix()}"
    reloaded = optuna.load_study(study_name="test_resume_study", storage=storage_url)
    assert len(reloaded.trials) == 4
    assert reloaded.trials[0].params == DAY7_SEARCH_SPACE_PARAMS
    baseline_flags = [bool(t.user_attrs.get("is_day7_baseline")) for t in reloaded.trials]
    assert baseline_flags[0] is True
    assert sum(baseline_flags) == 1

    csv_df = pd.read_csv(trials_csv)
    assert len(csv_df) == 4
    assert hist_png.exists()
    assert imp_png.exists()


def test_best_params_json_round_trip(tmp_path: Path):
    payload = {
        "study_name": "lendsense_day8_xgb",
        "best_trial_number": 7,
        "best_value_folds_0_2": 0.788123,
        "best_params": {
            "max_depth": 4,
            "min_child_weight": 42.5,
            "subsample": 0.85,
            "colsample_bytree": 0.62,
            "reg_lambda": 12.34,
        },
        "day7_baseline_trial_number": 0,
        "day7_baseline_value_folds_0_2": 0.7845,
    }
    path = tmp_path / "best_params.json"
    save_best_params(payload, path)
    loaded = load_best_params(path)
    assert loaded == payload
