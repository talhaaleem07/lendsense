"""Day 11 synthetic unit tests for final_model, final_eval, and explain modules."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from src.explain import explain_applicant
from src.final_eval import (
    evaluate_once,
    freeze_artifacts,
    stratified_bootstrap_roc_auc_only,
    stratified_bootstrap_test_metrics,
    verify_frozen_hashes,
)
from src.final_model import build_final_xgb_params
from src.policy import save_policy_thresholds
from src.xgb_cv import apply_categories, fit_categories, save_categories


def _make_synthetic_xgb_and_frame(n_rows: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "EXT_SOURCE_1": rng.uniform(0.05, 0.95, n_rows).astype(np.float32),
        "EXT_SOURCE_2": rng.uniform(0.05, 0.95, n_rows).astype(np.float32),
        "AMT_CREDIT": rng.lognormal(mean=11.0, sigma=0.5, size=n_rows).astype(np.float32),
        "TERM": rng.uniform(6.0, 36.0, n_rows).astype(np.float32),
        "BU_DEBT_TO_CREDIT": rng.uniform(0.0, 1.2, n_rows).astype(np.float32),
        "INS_DPD_MEAN_365D": rng.exponential(2.0, size=n_rows).astype(np.float32),
        "NAME_CONTRACT_TYPE": pd.Series(
            rng.choice(["Cash loans", "Revolving loans"], size=n_rows),
            dtype="str",
        ),
    })
    cats = fit_categories(df)
    X_cat = apply_categories(df, cats)
    logit = (
        -1.5
        - 2.2 * X_cat["EXT_SOURCE_1"].to_numpy()
        - 1.8 * X_cat["EXT_SOURCE_2"].to_numpy()
        + 0.25 * X_cat["INS_DPD_MEAN_365D"].to_numpy()
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob).astype(np.int64)

    clf = xgb.XGBClassifier(
        n_estimators=15,
        max_depth=3,
        learning_rate=0.1,
        tree_method="hist",
        enable_categorical=True,
        random_state=seed,
    )
    clf.fit(X_cat, y)
    return X_cat, y, cats, clf.get_booster()


def test_contributions_plus_bias_reproduce_margin() -> None:
    X_cat, _, _, booster = _make_synthetic_xgb_and_frame()
    dm = xgb.DMatrix(X_cat, enable_categorical=True)
    contribs = np.asarray(booster.predict(dm, pred_contribs=True), dtype=np.float64)
    margins = np.asarray(booster.predict(dm, output_margin=True), dtype=np.float64)

    max_err = float(np.max(np.abs(contribs.sum(axis=1) - margins)))
    assert max_err <= 1e-4


def test_explain_applicant_returns_five_items_sorted_by_abs_contrib() -> None:
    X_cat, _, _, booster = _make_synthetic_xgb_and_frame()
    row = X_cat.iloc[[0]].copy()
    items = explain_applicant(row, booster, top_k=5, atol=1e-4)

    assert len(items) == 5
    abs_vals = [float(x["abs_contribution"]) for x in items]
    assert abs_vals == sorted(abs_vals, reverse=True)
    for item in items:
        assert abs(item["abs_contribution"] - abs(item["contribution"])) <= 1e-12
        assert item["direction"] in ("raises risk", "lowers risk", "neutral")
        assert item["friendly_name"]


def _setup_synthetic_frozen_env(tmp_path: Path, *, seed: int = 42) -> dict[str, Path]:
    X_cat, y, cats, booster = _make_synthetic_xgb_and_frame(n_rows=180, seed=seed)

    # Synthetic train & test parquet using exact schema expectations
    train_df = X_cat.copy()
    train_df["TARGET"] = y
    train_df["SK_ID_CURR"] = np.arange(1000, 1000 + len(train_df), dtype=np.int64)
    train_df["CODE_GENDER"] = "F"

    test_df = X_cat.iloc[:60].copy()
    # Inject unseen categorical token in synthetic test frame
    test_df["NAME_CONTRACT_TYPE"] = test_df["NAME_CONTRACT_TYPE"].astype("object")
    test_df.iloc[0, test_df.columns.get_loc("NAME_CONTRACT_TYPE")] = "UNSEEN_PROMO_LOAN"
    test_df["TARGET"] = y[:60]
    test_df["SK_ID_CURR"] = np.arange(9000, 9000 + len(test_df), dtype=np.int64)
    test_df["CODE_GENDER"] = "M"

    features_train_path = tmp_path / "features_train.parquet"
    features_test_path = tmp_path / "features_test.parquet"
    train_df.to_parquet(features_train_path, index=False)
    test_df.to_parquet(features_test_path, index=False)

    xgb_path = tmp_path / "xgb_final.json"
    booster.save_model(xgb_path)

    dm_tr = xgb.DMatrix(X_cat, enable_categorical=True)
    raw_tr = np.asarray(booster.predict(dm_tr), dtype=np.float64)
    oof_path = tmp_path / "oof_xgb_tuned.npy"
    np.save(oof_path, raw_tr)

    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_tr, y)
    calibrator_path = tmp_path / "calibrator_isotonic.joblib"
    joblib.dump(calibrator, calibrator_path)

    categories_path = save_categories(cats, tmp_path / "categories.json")
    thresholds_path = tmp_path / "policy_thresholds.json"
    save_policy_thresholds(
        {
            "model_name": "synthetic_xgb",
            "t_low": 0.15,
            "t_high": 0.35,
            "costs": {"C_FN": 5.0, "C_FP": 1.0, "C_REVIEW": 0.5, "review_capacity": 0.15},
            "risk_bands": {
                "low": {"lt": 0.15, "action": "approve"},
                "medium": {"ge": 0.15, "lt": 0.35, "action": "review"},
                "high": {"ge": 0.35, "action": "reject"},
            },
        },
        thresholds_path,
    )

    meta_path = tmp_path / "final_model_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_train_rows": len(X_cat),
                "n_features": X_cat.shape[1],
                "feature_names": list(X_cat.columns),
                "n_estimators": 15,
                "params": {
                    "max_depth": 3,
                    "min_child_weight": 1.0,
                    "subsample": 1.0,
                    "colsample_bytree": 1.0,
                    "reg_lambda": 1.0,
                },
            },
            f,
            indent=2,
        )

    cv_summary_path = tmp_path / "xgb_tuned_summary.json"
    with open(cv_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cv_roc_auc_mean": 0.78,
                "cv_roc_auc_std": 0.01,
                "cv_pr_auc_mean": 0.40,
                "best_iteration_mean": 14.0,
            },
            f,
            indent=2,
        )

    frozen_hashes_path = tmp_path / "frozen_hashes.json"
    protocol_path = tmp_path / "test_protocol.md"
    lock_path = tmp_path / ".test_evaluated"
    results_path = tmp_path / "test_results.json"

    freeze_artifacts(
        frozen_hashes_path=frozen_hashes_path,
        protocol_out_path=protocol_path,
        features_train_path=features_train_path,
        raw_oof_path=oof_path,
        xgb_path=xgb_path,
        meta_path=meta_path,
        calibrator_path=calibrator_path,
        thresholds_path=thresholds_path,
        categories_path=categories_path,
        logreg_path=tmp_path / "nonexistent_lr.joblib",
        mlp_pt_path=tmp_path / "nonexistent_mlp.pt",
        mlp_prep_path=tmp_path / "nonexistent_prep.joblib",
        compute_cv_bootstrap=False,
    )

    return {
        "features_test_path": features_test_path,
        "frozen_hashes_path": frozen_hashes_path,
        "lock_path": lock_path,
        "results_path": results_path,
        "cv_summary_path": cv_summary_path,
        "xgb_path": xgb_path,
        "meta_path": meta_path,
        "calibrator_path": calibrator_path,
        "thresholds_path": thresholds_path,
        "categories_path": categories_path,
        "plot_roc": tmp_path / "roc.png",
        "plot_cal": tmp_path / "cal.png",
        "plot_zones": tmp_path / "zones.png",
    }


def test_one_time_lock_refuses_second_evaluation(tmp_path: Path) -> None:
    env = _setup_synthetic_frozen_env(tmp_path)
    res = evaluate_once(
        features_test_path=env["features_test_path"],
        frozen_hashes_path=env["frozen_hashes_path"],
        lock_path=env["lock_path"],
        results_out_path=env["results_path"],
        tuned_summary_path=env["cv_summary_path"],
        plot_roc_pr_path=env["plot_roc"],
        plot_cal_path=env["plot_cal"],
        plot_zones_path=env["plot_zones"],
        n_bootstrap=20,
    )
    assert res["n_test_rows"] == 60
    assert env["lock_path"].exists()
    assert env["results_path"].exists()

    with pytest.raises(RuntimeError, match="lock file already exists"):
        evaluate_once(
            features_test_path=env["features_test_path"],
            frozen_hashes_path=env["frozen_hashes_path"],
            lock_path=env["lock_path"],
            results_out_path=env["results_path"],
            tuned_summary_path=env["cv_summary_path"],
            n_bootstrap=20,
        )


def test_frozen_hash_check_aborts_when_file_changes(tmp_path: Path) -> None:
    env = _setup_synthetic_frozen_env(tmp_path)
    # Tamper with frozen thresholds file after freezing
    with open(env["thresholds_path"], "a", encoding="utf-8") as f:
        f.write("\n")

    with pytest.raises(RuntimeError, match="integrity check failed"):
        verify_frozen_hashes(env["frozen_hashes_path"])

    with pytest.raises(RuntimeError, match="integrity check failed"):
        evaluate_once(
            features_test_path=env["features_test_path"],
            frozen_hashes_path=env["frozen_hashes_path"],
            lock_path=env["lock_path"],
            results_out_path=env["results_path"],
            tuned_summary_path=env["cv_summary_path"],
            n_bootstrap=20,
        )
    # Tamper abort occurred BEFORE test file was read, so lock should not be marked evaluated
    assert not env["lock_path"].exists()


def test_unseen_category_levels_map_to_nan_consistently_on_test_like_frame() -> None:
    train_df = pd.DataFrame({
        "NAME_CONTRACT_TYPE": pd.Series(["Cash loans", "Revolving loans", "Cash loans"], dtype="str"),
        "AMT_CREDIT": np.array([100.0, 200.0, 300.0], dtype=np.float32),
    })
    cats = fit_categories(train_df)

    test_like_1 = pd.DataFrame({
        "NAME_CONTRACT_TYPE": pd.Series(["Cash loans", "TOTALLY_UNSEEN_TYPE", np.nan], dtype="str"),
        "AMT_CREDIT": np.array([150.0, 250.0, 350.0], dtype=np.float32),
    })
    test_like_2 = pd.DataFrame({
        "NAME_CONTRACT_TYPE": pd.Series(["Cash loans", "TOTALLY_UNSEEN_TYPE", np.nan], dtype="object"),
        "AMT_CREDIT": np.array([150.0, 250.0, 350.0], dtype=np.float32),
    })

    mapped_1 = apply_categories(test_like_1, cats)
    mapped_2 = apply_categories(test_like_2, cats)
    for mapped in (mapped_1, mapped_2):
        assert list(mapped["NAME_CONTRACT_TYPE"].cat.categories) == ["Cash loans", "Revolving loans"]
        assert mapped["NAME_CONTRACT_TYPE"].iloc[0] == "Cash loans"
        assert pd.isna(mapped["NAME_CONTRACT_TYPE"].iloc[1])
        assert pd.isna(mapped["NAME_CONTRACT_TYPE"].iloc[2])


def test_bootstrap_functions_are_reproducible_with_same_seed() -> None:
    rng = np.random.default_rng(7)
    y = rng.binomial(1, 0.15, size=250).astype(np.int64)
    raw = np.clip(0.1 + 0.4 * y + rng.normal(0.0, 0.15, size=250), 0.001, 0.999)
    cal = np.clip(raw * 0.9, 0.0, 1.0)

    roc_1 = stratified_bootstrap_roc_auc_only(y, raw, n_bootstrap=50, seed=42)
    roc_2 = stratified_bootstrap_roc_auc_only(y, raw, n_bootstrap=50, seed=42)
    assert roc_1 == roc_2

    boot_1 = stratified_bootstrap_test_metrics(y, raw, cal, 0.15, 0.35, n_bootstrap=50, seed=42)
    boot_2 = stratified_bootstrap_test_metrics(y, raw, cal, 0.15, 0.35, n_bootstrap=50, seed=42)
    assert boot_1 == boot_2
    assert boot_1["raw_roc_auc"]["ci_95_low"] <= boot_1["raw_roc_auc"]["ci_95_high"]
    assert boot_1["policy_cost_per_app"]["ci_95_low"] <= boot_1["policy_cost_per_app"]["ci_95_high"]
