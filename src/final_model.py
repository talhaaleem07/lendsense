"""Day 11 Step 1: Train the final LendSense models on 100% of training data.

Trains strictly on data/features_train.parquet (held-out test parquets are
never opened or referenced):
  1. Official model: tuned XGBoost with best hyperparameters from
     models/best_params.json, learning_rate=0.02, and fixed n_estimators=1677
     (derived from 5-fold CV mean best_iteration 1676.2 + 1), saved to
     models/xgb_final.json + models/final_model_meta.json.
  2. Secondary comparison models (same future single test evaluation, never
     used for model selection):
     - Logistic Regression (Day 6 pipeline, C=0.1) -> models/logreg_final.joblib
     - PyTorch Tabular MLP (Day 9 architecture & preprocessing, fixed 6 epochs
       from median best_epoch) -> models/mlp_final.pt +
       models/mlp_final_preprocessor.joblib

Usage:
    python -m src.final_model --train
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score

from src.baseline import C_GRID, build_pipeline, split_feature_types
from src.features import DEFAULT_FEATURES_TRAIN_PATH, DROP_COLS, _get_peak_rss_mb
from src.mlp_cv import (
    BATCH_SIZE,
    DROPOUTS,
    HIDDEN_DIMS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    FoldNumericPreprocessor,
    TabularRiskMLP,
    _predict_in_batches,
    configure_torch_threads,
    encode_categoricals_with_vocab,
    set_all_seeds,
)
from src.xgb_cv import (
    DEFAULT_CATEGORIES_OUT_PATH,
    SEED,
    apply_categories,
    load_categories,
    load_train_X_y,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BEST_PARAMS_PATH = PROJECT_ROOT / "models" / "best_params.json"
DEFAULT_XGB_TUNED_SUMMARY_PATH = PROJECT_ROOT / "models" / "xgb_tuned_summary.json"
DEFAULT_MLP_SUMMARY_PATH = PROJECT_ROOT / "models" / "mlp_summary.json"

DEFAULT_XGB_FINAL_PATH = PROJECT_ROOT / "models" / "xgb_final.json"
DEFAULT_FINAL_META_PATH = PROJECT_ROOT / "models" / "final_model_meta.json"
DEFAULT_LOGREG_FINAL_PATH = PROJECT_ROOT / "models" / "logreg_final.joblib"
DEFAULT_MLP_FINAL_PATH = PROJECT_ROOT / "models" / "mlp_final.pt"
DEFAULT_MLP_PREP_PATH = PROJECT_ROOT / "models" / "mlp_final_preprocessor.joblib"
DEFAULT_SECONDARY_META_PATH = PROJECT_ROOT / "models" / "secondary_models_meta.json"

OFFICIAL_LR_C = 0.1 if 0.1 in C_GRID else float(C_GRID[0])
OFFICIAL_XGB_LEARNING_RATE = 0.02


def build_final_xgb_params(
    best_params_path: Path = DEFAULT_BEST_PARAMS_PATH,
    tuned_summary_path: Path = DEFAULT_XGB_TUNED_SUMMARY_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct frozen Day 11 XGBoost parameters and tree-count rationale."""
    with open(best_params_path, encoding="utf-8") as f:
        best_payload = json.load(f)
    with open(tuned_summary_path, encoding="utf-8") as f:
        summary_payload = json.load(f)

    best_hp = dict(best_payload["best_params"])
    mean_best_iter = float(summary_payload["best_iteration_mean"])
    # XGBoost iterations are 0-indexed, so mean best_iteration 1676.2 -> 1677 trees.
    n_estimators = int(round(mean_best_iter)) + 1

    params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": OFFICIAL_XGB_LEARNING_RATE,
        "max_depth": int(best_hp["max_depth"]),
        "min_child_weight": float(best_hp["min_child_weight"]),
        "subsample": float(best_hp["subsample"]),
        "colsample_bytree": float(best_hp["colsample_bytree"]),
        "reg_lambda": float(best_hp["reg_lambda"]),
        "tree_method": "hist",
        "enable_categorical": True,
        "scale_pos_weight": 1,
        "eval_metric": "auc",
        "random_state": SEED,
    }
    derivation = {
        "cv_best_iteration_mean": mean_best_iter,
        "cv_best_iterations": list(summary_payload.get("best_iterations", [])),
        "n_estimators_formula": "int(round(best_iteration_mean)) + 1 (zero-indexed best_iteration -> tree count)",
        "source_trial_number": int(best_payload.get("best_trial_number", -1)),
    }
    return params, derivation


def verify_no_dropped_cols(X: pd.DataFrame) -> None:
    """Assert DROP_COLS and TARGET are strictly absent from feature matrix X."""
    leaked = [col for col in DROP_COLS if col in X.columns]
    if leaked:
        raise AssertionError(f"DROP_COLS leaked into model matrix: {leaked}")
    if "TARGET" in X.columns:
        raise AssertionError("TARGET leaked into model matrix.")


def train_final_xgboost(
    X_cat: pd.DataFrame,
    y: np.ndarray,
    params: dict[str, Any],
    derivation: dict[str, Any],
    *,
    xgb_out_path: Path = DEFAULT_XGB_FINAL_PATH,
    meta_out_path: Path = DEFAULT_FINAL_META_PATH,
    categories_filename: str = "categories.json",
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Fit official XGBClassifier on 100% of training rows, verify reload, save meta."""
    verify_no_dropped_cols(X_cat)
    expected_trees = int(params["n_estimators"])

    t_start = time.perf_counter()
    clf = xgb.XGBClassifier(**params)
    clf.fit(X_cat, y, verbose=False)
    fit_seconds = float(time.perf_counter() - t_start)

    xgb_out_path.parent.mkdir(parents=True, exist_ok=True)
    booster = clf.get_booster()
    booster.save_model(xgb_out_path)
    del clf
    gc.collect()

    # Reload native booster to verify serialization integrity and tree count
    reloaded = xgb.Booster()
    reloaded.load_model(xgb_out_path)
    n_trees_loaded = int(reloaded.num_boosted_rounds())
    if n_trees_loaded != expected_trees:
        raise AssertionError(f"Expected {expected_trees} trees in {xgb_out_path}, got {n_trees_loaded}")
    if reloaded.feature_names is not None and list(reloaded.feature_names) != list(X_cat.columns):
        raise AssertionError("Reloaded booster feature_names do not match X_cat columns order.")

    dm_train = xgb.DMatrix(X_cat, enable_categorical=True)
    train_preds = np.asarray(reloaded.predict(dm_train), dtype=np.float64)
    del dm_train, reloaded
    gc.collect()

    if not np.all(np.isfinite(train_preds)):
        raise AssertionError("Final XGBoost train predictions contain NaN or inf.")
    if np.any(train_preds < 0.0) or np.any(train_preds > 1.0):
        raise AssertionError("Final XGBoost train predictions fall outside [0, 1].")

    default_rate = float(np.mean(y))
    in_sample_roc = float(roc_auc_score(y, train_preds))
    in_sample_pr = float(average_precision_score(y, train_preds))

    resolved_cat_cols = list(cat_cols) if cat_cols is not None else [
        c for c in X_cat.columns if isinstance(X_cat[c].dtype, pd.CategoricalDtype)
    ]
    resolved_num_cols = list(num_cols) if num_cols is not None else [
        c for c in X_cat.columns if c not in set(resolved_cat_cols)
    ]

    meta_payload: dict[str, Any] = {
        "model_name": "xgboost_tuned_final",
        "training_date": dt.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "xgboost_version": str(xgb.__version__),
        "n_train_rows": int(len(X_cat)),
        "train_default_rate": default_rate,
        "n_features": int(X_cat.shape[1]),
        "n_num_features": len(resolved_num_cols),
        "n_cat_features": len(resolved_cat_cols),
        "feature_names": list(X_cat.columns),
        "num_features": resolved_num_cols,
        "cat_features": resolved_cat_cols,
        "categories_file": categories_filename,
        "xgb_model_file": xgb_out_path.name,
        "n_estimators": expected_trees,
        "n_trees_verified_after_reload": n_trees_loaded,
        "n_estimators_derivation": derivation,
        "params": params,
        "early_stopping_used": False,
        "fit_seconds": round(fit_seconds, 2),
        "train_in_sample_sanity": {
            "warning": "IN-SAMPLE ON 100% TRAIN DATA ONLY (optimistic; not used for evaluation or selection)",
            "min_pred": float(train_preds.min()),
            "max_pred": float(train_preds.max()),
            "mean_pred": float(train_preds.mean()),
            "mean_abs_diff_vs_default_rate": float(abs(train_preds.mean() - default_rate)),
            "in_sample_roc_auc": in_sample_roc,
            "in_sample_pr_auc": in_sample_pr,
        },
        "peak_rss_mb": _get_peak_rss_mb(),
    }
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    del train_preds
    gc.collect()
    return meta_payload


def train_final_logreg(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    *,
    out_path: Path = DEFAULT_LOGREG_FINAL_PATH,
    C: float = OFFICIAL_LR_C,
) -> dict[str, Any]:
    """Fit secondary Day 6 Logistic Regression pipeline (C=0.1) on 100% train rows."""
    verify_no_dropped_cols(X_raw)
    num_cols, cat_cols = split_feature_types(X_raw)
    pipe = build_pipeline(num_cols, cat_cols, C=float(C))

    t_start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X_raw, y)
    fit_seconds = float(time.perf_counter() - t_start)

    n_conv_warnings = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))
    clf = pipe.named_steps["classifier"]
    n_iter = int(clf.n_iter_[0])
    n_encoded = int(clf.coef_.shape[1])

    train_preds = pipe.predict_proba(X_raw)[:, 1]
    in_sample_roc = float(roc_auc_score(y, train_preds))
    mean_pred = float(train_preds.mean())
    del train_preds
    gc.collect()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_path, compress=3)
    del pipe
    gc.collect()

    return {
        "status": "trained",
        "model": "LogisticRegression + all tables",
        "artifact": out_path.name,
        "C": float(C),
        "n_train_rows": int(len(X_raw)),
        "n_raw_features": int(X_raw.shape[1]),
        "n_encoded_features": n_encoded,
        "n_iter": n_iter,
        "convergence_warnings": n_conv_warnings,
        "fit_seconds": round(fit_seconds, 2),
        "train_in_sample_roc_auc": in_sample_roc,
        "train_in_sample_mean_pred": mean_pred,
        "peak_rss_mb": _get_peak_rss_mb(),
    }


def train_final_mlp(
    X_num_df: pd.DataFrame,
    X_cat_df: pd.DataFrame,
    y: np.ndarray,
    categories_map: dict[str, list[str]],
    *,
    mlp_summary_path: Path = DEFAULT_MLP_SUMMARY_PATH,
    pt_out_path: Path = DEFAULT_MLP_FINAL_PATH,
    prep_out_path: Path = DEFAULT_MLP_PREP_PATH,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
) -> dict[str, Any]:
    """Fit secondary Day 9 PyTorch MLP on 100% train rows for fixed median best_epoch."""
    with open(mlp_summary_path, encoding="utf-8") as f:
        mlp_summary = json.load(f)
    fixed_epochs = max(1, int(round(float(mlp_summary["best_epoch_median"]))))

    configure_torch_threads(leave_free_cores=1)
    set_all_seeds(SEED)

    t_start = time.perf_counter()
    num_preprocessor = FoldNumericPreprocessor()
    X_num_arr = num_preprocessor.fit_transform(X_num_df)
    cat_cols = list(categories_map.keys())
    X_cat_arr, cat_cardinalities = encode_categoricals_with_vocab(X_cat_df[cat_cols], categories_map)

    if not np.all(np.isfinite(X_num_arr)):
        raise AssertionError("NaN or inf reached final MLP numeric training array.")

    # Free pandas DataFrames passed in before allocating PyTorch batches
    del X_num_df, X_cat_df
    gc.collect()

    model = TabularRiskMLP(
        num_numeric_features=X_num_arr.shape[1],
        cat_cardinalities=cat_cardinalities,
        hidden_dims=HIDDEN_DIMS,
        dropouts=DROPOUTS,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_train = len(X_num_arr)
    gen = torch.Generator().manual_seed(SEED)
    y_f32 = y.astype(np.float32, copy=False)

    epoch_losses: list[float] = []
    for epoch in range(1, fixed_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = torch.randperm(n_train, generator=gen).numpy()
        total_loss = 0.0
        total_samples = 0
        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            idx = perm[start:end]
            if len(idx) == 1 and n_train > 1:
                continue
            xb_n = torch.from_numpy(X_num_arr[idx])
            xb_c = torch.from_numpy(X_cat_arr[idx]).long()
            yb = torch.from_numpy(y_f32[idx])

            optimizer.zero_grad()
            logits = model(xb_n, xb_c)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            bs = len(idx)
            total_loss += float(loss.item()) * bs
            total_samples += bs

        ep_loss = total_loss / max(1, total_samples)
        epoch_losses.append(round(ep_loss, 6))
        print(
            f"  [MLP Final | Epoch {epoch:02d}/{fixed_epochs}] train_loss={ep_loss:.5f} | "
            f"{time.perf_counter() - t_ep:.1f}s",
            flush=True,
        )

    train_preds = _predict_in_batches(model, X_num_arr, X_cat_arr)
    in_sample_roc = float(roc_auc_score(y, train_preds))
    mean_pred = float(train_preds.mean())
    fit_seconds = float(time.perf_counter() - t_start)

    n_num_preprocessed = int(X_num_arr.shape[1])
    del train_preds, X_num_arr, X_cat_arr
    gc.collect()

    pt_out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "state_dict": model.state_dict(),
        "num_numeric_features": n_num_preprocessed,
        "cat_cardinalities": cat_cardinalities,
        "hidden_dims": list(HIDDEN_DIMS),
        "dropouts": list(DROPOUTS),
        "fixed_epochs": fixed_epochs,
        "seed": SEED,
        "torch_version": str(torch.__version__),
    }
    torch.save(checkpoint_payload, pt_out_path)

    prep_out_path.parent.mkdir(parents=True, exist_ok=True)
    prep_payload = {
        "num_preprocessor": num_preprocessor,
        "num_cols": list(num_preprocessor.input_cols_),
        "cat_cols": cat_cols,
        "categories_map": categories_map,
        "cat_cardinalities": cat_cardinalities,
    }
    joblib.dump(prep_payload, prep_out_path, compress=3)

    del model
    gc.collect()

    return {
        "status": "trained",
        "model": "PyTorch MLP",
        "artifact_weights": pt_out_path.name,
        "artifact_preprocessor": prep_out_path.name,
        "fixed_epochs": fixed_epochs,
        "fixed_epochs_source": "median best_epoch from models/mlp_summary.json",
        "early_stopping_used": False,
        "lr_scheduler_used": False,
        "n_train_rows": int(len(y)),
        "n_preprocessed_numeric_dim": n_num_preprocessed,
        "n_missing_indicators": len(num_preprocessor.missing_indicator_cols_),
        "n_dropped_constant": len(num_preprocessor.dropped_constant_cols_),
        "cat_cardinalities": cat_cardinalities,
        "epoch_losses": epoch_losses,
        "fit_seconds": round(fit_seconds, 2),
        "train_in_sample_roc_auc": in_sample_roc,
        "train_in_sample_mean_pred": mean_pred,
        "peak_rss_mb": _get_peak_rss_mb(),
    }


def run_final_training(
    *,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    categories_path: Path = DEFAULT_CATEGORIES_OUT_PATH,
    best_params_path: Path = DEFAULT_BEST_PARAMS_PATH,
    tuned_summary_path: Path = DEFAULT_XGB_TUNED_SUMMARY_PATH,
    mlp_summary_path: Path = DEFAULT_MLP_SUMMARY_PATH,
    xgb_out_path: Path = DEFAULT_XGB_FINAL_PATH,
    meta_out_path: Path = DEFAULT_FINAL_META_PATH,
    logreg_out_path: Path = DEFAULT_LOGREG_FINAL_PATH,
    mlp_pt_out_path: Path = DEFAULT_MLP_FINAL_PATH,
    mlp_prep_out_path: Path = DEFAULT_MLP_PREP_PATH,
    secondary_meta_out_path: Path = DEFAULT_SECONDARY_META_PATH,
    skip_secondary: bool = False,
) -> dict[str, Any]:
    """Train official XGBoost (and secondary comparison models) on 100% training data."""
    t_total_start = time.perf_counter()
    print("=== Day 11 Step 1: Training Final Models on 100% Training Data ===", flush=True)
    X, y, num_cols, cat_cols = load_train_X_y(features_train_path)
    categories_map = load_categories(categories_path)
    verify_no_dropped_cols(X)
    print(
        f"Loaded train X={X.shape} (num={len(num_cols)}, cat={len(cat_cols)}), "
        f"default_rate={y.mean():.6f}, RSS={_get_peak_rss_mb():.1f} MB",
        flush=True,
    )

    secondary_summary: dict[str, Any] = {
        "training_date": dt.datetime.now().isoformat(timespec="seconds"),
        "note": "Secondary comparison models only (NOT candidates for model selection).",
    }

    if not skip_secondary:
        print("\n[1/3] Fitting secondary Logistic Regression (Day 6 pipeline, C=0.1)...", flush=True)
        try:
            lr_info = train_final_logreg(X, y, out_path=logreg_out_path, C=OFFICIAL_LR_C)
            secondary_summary["logistic_regression_full"] = lr_info
            print(
                f"  LR final done in {lr_info['fit_seconds']:.1f}s | n_iter={lr_info['n_iter']} | "
                f"encoded_cols={lr_info['n_encoded_features']} | IN-SAMPLE ROC={lr_info['train_in_sample_roc_auc']:.4f} | "
                f"RSS={lr_info['peak_rss_mb']:.1f} MB",
                flush=True,
            )
        except Exception as exc:
            secondary_summary["logistic_regression_full"] = {"status": "skipped", "reason": repr(exc)}
            print(f"  [WARN] Secondary LR skipped due to: {exc!r}", flush=True)
    else:
        secondary_summary["logistic_regression_full"] = {"status": "skipped", "reason": "--skip-secondary"}

    print("\n[2/3] Fitting official XGBoost final model (n_estimators=1677, lr=0.02, no early stopping)...", flush=True)
    apply_categories(X, categories_map, inplace=True)
    params, derivation = build_final_xgb_params(best_params_path, tuned_summary_path)
    xgb_meta = train_final_xgboost(
        X,
        y,
        params,
        derivation,
        xgb_out_path=xgb_out_path,
        meta_out_path=meta_out_path,
        categories_filename=categories_path.name,
        num_cols=num_cols,
        cat_cols=cat_cols,
    )
    in_s = xgb_meta["train_in_sample_sanity"]
    print(
        f"  XGBoost final done in {xgb_meta['fit_seconds']:.1f}s | trees_verified={xgb_meta['n_trees_verified_after_reload']} | "
        f"mean_pred={in_s['mean_pred']:.6f} (train={xgb_meta['train_default_rate']:.6f}) | "
        f"IN-SAMPLE ROC-AUC={in_s['in_sample_roc_auc']:.4f} | PR-AUC={in_s['in_sample_pr_auc']:.4f} | "
        f"RSS={xgb_meta['peak_rss_mb']:.1f} MB",
        flush=True,
    )

    if not skip_secondary:
        print("\n[3/3] Fitting secondary PyTorch MLP (Day 9 arch/preprocessing, fixed 6 epochs)...", flush=True)
        X_num_df = X[num_cols]
        X_cat_df = X[list(categories_map.keys())]
        # Release main full DataFrame reference immediately before preprocessing/tensors
        del X
        gc.collect()
        try:
            mlp_info = train_final_mlp(
                X_num_df,
                X_cat_df,
                y,
                categories_map,
                mlp_summary_path=mlp_summary_path,
                pt_out_path=mlp_pt_out_path,
                prep_out_path=mlp_prep_out_path,
            )
            secondary_summary["pytorch_mlp"] = mlp_info
            print(
                f"  MLP final done in {mlp_info['fit_seconds']:.1f}s | epochs={mlp_info['fixed_epochs']} | "
                f"num_dims={mlp_info['n_preprocessed_numeric_dim']} | IN-SAMPLE ROC={mlp_info['train_in_sample_roc_auc']:.4f} | "
                f"RSS={mlp_info['peak_rss_mb']:.1f} MB",
                flush=True,
            )
        except Exception as exc:
            secondary_summary["pytorch_mlp"] = {"status": "skipped", "reason": repr(exc)}
            print(f"  [WARN] Secondary MLP skipped due to: {exc!r}", flush=True)
    else:
        del X
        gc.collect()
        secondary_summary["pytorch_mlp"] = {"status": "skipped", "reason": "--skip-secondary"}

    secondary_summary["total_runtime_seconds"] = round(float(time.perf_counter() - t_total_start), 2)
    secondary_meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(secondary_meta_out_path, "w", encoding="utf-8") as f:
        json.dump(secondary_summary, f, indent=2)

    print(
        f"\nCompleted Step 1 in {secondary_summary['total_runtime_seconds']:.1f}s "
        f"(test parquets never touched).",
        flush=True,
    )
    return {"xgb_meta": xgb_meta, "secondary_meta": secondary_summary}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final LendSense models on 100% training data.")
    parser.add_argument("--train", action="store_true", help="Run full 100%%-train final fitting.")
    parser.add_argument("--skip-secondary", action="store_true", help="Train only the official XGBoost model.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.train:
        print("Pass --train to fit the final models on 100% of training data.")
        return 1
    run_final_training(skip_secondary=bool(args.skip_secondary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
