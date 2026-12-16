"""Leakage-safe 5-fold CV XGBoost model for LendSense (Day 7).

Trains an XGBoost classifier on data/features_train.parquet using the exact
Day 4 stratified 5-fold splits (models/cv_folds.npy) and Day 4 DROP_COLS
exclusions. Held-out test parquets are never opened or referenced.

Key design guarantees:
- Memory-safe float32 numeric matrix + fixed training-table category vocabularies
  persisted to models/categories.json (detecting pandas 3.x str/string/object).
- Clean early stopping: inside each outer fold, the outer training indices are
  split 90/10 (stratified, random_state=42) into inner-train and inner-eval sets.
  The outer validation fold is never seen during fitting or early stopping.
- Unweighted probabilities (scale_pos_weight=1) so Day 10 calibration receives
  honest out-of-fold risk estimates.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

# MLflow 3.x requires explicit opt-in for local ./mlruns file-store tracking
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.features import (
    DEFAULT_FEATURES_TRAIN_PATH,
    DROP_COLS,
    RATIO_COLS,
    _get_peak_rss_mb,
    get_X_y,
)

SEED = 42
N_SPLITS = 5
INNER_ES_FRACTION = 0.10
LEAKAGE_AUC_THRESHOLD = 0.82
GAIN_DOMINANCE_THRESHOLD = 0.30
MLFLOW_EXPERIMENT_NAME = "lendsense-day7-xgb"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FOLDS_PATH = PROJECT_ROOT / "models" / "cv_folds.npy"
DEFAULT_LOGREG_SUMMARY_PATH = PROJECT_ROOT / "models" / "logreg_full_summary.json"
DEFAULT_CATEGORIES_OUT_PATH = PROJECT_ROOT / "models" / "categories.json"
DEFAULT_OOF_XGB_PATH = PROJECT_ROOT / "models" / "oof_xgb.npy"
DEFAULT_XGB_IMPORTANCE_PATH = PROJECT_ROOT / "models" / "xgb_importance.json"
DEFAULT_XGB_SUMMARY_PATH = PROJECT_ROOT / "models" / "xgb_summary.json"
DEFAULT_XGB_PLOT_PATH = PROJECT_ROOT / "reports" / "xgb_feature_importance.png"
DEFAULT_MLRUNS_DIR = PROJECT_ROOT / "mlruns"

DEFAULT_XGB_PARAMS: dict[str, object] = {
    "n_estimators": 3000,
    "learning_rate": 0.02,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 30,
    "reg_lambda": 5,
    "tree_method": "hist",
    "enable_categorical": True,
    "eval_metric": "auc",
    "early_stopping_rounds": 100,
    "scale_pos_weight": 1,
    "random_state": SEED,
}


def detect_categorical_columns(X: pd.DataFrame) -> list[str]:
    """Detect categorical columns across pandas 2.x/3.x (object, string, str, category)."""
    cat_cols: list[str] = []
    seen: set[str] = set()
    for col in X.select_dtypes(include=["object", "string", "str", "category"]).columns:
        if col not in seen:
            cat_cols.append(col)
            seen.add(col)

    for col in X.columns:
        if col in seen:
            continue
        dtype = X[col].dtype
        if (
            isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or str(dtype) in ("object", "string", "str")
        ):
            cat_cols.append(col)
            seen.add(col)
    return cat_cols


def fit_categories(
    X: pd.DataFrame,
    cat_cols: list[str] | None = None,
) -> dict[str, list[str]]:
    """Build fixed sorted category vocabularies from the training table only."""
    cols = detect_categorical_columns(X) if cat_cols is None else list(cat_cols)
    categories_map: dict[str, list[str]] = {}
    for col in cols:
        s = X[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            vals = [str(v) for v in s.cat.categories if pd.notna(v)]
            categories_map[col] = sorted(dict.fromkeys(vals))
        else:
            vals = [str(v) for v in s.dropna().astype(str).unique().tolist()]
            categories_map[col] = sorted(dict.fromkeys(vals))
    return categories_map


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
        # Mask unseen values before casting to avoid Pandas4Warning
        out[col] = s.where(s.isin(cats_list)).astype(cat_dtype)
    return out


def save_categories(
    categories_map: dict[str, list[str]],
    path: Path = DEFAULT_CATEGORIES_OUT_PATH,
) -> Path:
    """Persist categorical vocabularies to JSON for identical held-out mapping on Day 11."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(categories_map, f, indent=2)
    return path


def load_categories(path: Path = DEFAULT_CATEGORIES_OUT_PATH) -> dict[str, list[str]]:
    """Load persisted categorical vocabularies from JSON."""
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return {str(k): [str(v) for v in vals] for k, vals in payload.items()}


def prepare_X_y(
    df: pd.DataFrame,
    *,
    inplace: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Extract (X, y) matching get_X_y exclusions, keeping numeric X as float32."""
    if "TARGET" not in df.columns:
        raise KeyError("Expected 'TARGET' column in dataframe passed to prepare_X_y().")

    has_all_ratios = all(col in df.columns for col in RATIO_COLS)
    has_ratio_inputs = {"AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY"}.issubset(df.columns)

    if not has_all_ratios and has_ratio_inputs:
        X, y_series = get_X_y(df)
        y = y_series.to_numpy(dtype=np.int64, copy=False)
    else:
        working = df if inplace else df.copy()
        y = working["TARGET"].to_numpy(dtype=np.int64, copy=True)
        cols_to_drop = [col for col in DROP_COLS if col in working.columns]
        if inplace:
            working.drop(columns=cols_to_drop, inplace=True)
            X = working
        else:
            X = working.drop(columns=cols_to_drop)

    # Verify DROP_COLS and TARGET are strictly absent
    leaked = [col for col in DROP_COLS if col in X.columns]
    if leaked:
        raise AssertionError(f"DROP_COLS leaked into model matrix X: {leaked}")
    if "TARGET" in X.columns:
        raise AssertionError("TARGET found inside model matrix X.")

    cat_cols = detect_categorical_columns(X)
    cat_set = set(cat_cols)
    num_cols = [col for col in X.columns if col not in cat_set]

    for col in num_cols:
        if X[col].dtype != np.float32:
            X[col] = X[col].astype(np.float32)
        vals = X[col].to_numpy(dtype=np.float32, copy=False)
        n_inf = int(np.isinf(vals).sum())
        if n_inf > 0:
            raise AssertionError(f"Numeric column {col} contains {n_inf} inf values.")

    return X, y, num_cols, cat_cols


def load_train_X_y(
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Load only needed columns from features_train.parquet to minimize peak RAM."""
    schema_names = pq.ParquetFile(features_train_path).schema_arrow.names
    if "TARGET" not in schema_names:
        raise KeyError(f"Expected 'TARGET' column in {features_train_path}")

    drop_except_target = set(DROP_COLS) - {"TARGET"}
    cols_to_read = [c for c in schema_names if c not in drop_except_target]
    df = pd.read_parquet(features_train_path, columns=cols_to_read)
    X, y, num_cols, cat_cols = prepare_X_y(df, inplace=True)
    del df
    gc.collect()
    return X, y, num_cols, cat_cols


def make_inner_early_stopping_split(
    outer_train_idx: np.ndarray,
    y_arr: np.ndarray,
    *,
    es_size: float = INNER_ES_FRACTION,
    random_state: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Create stratified 90/10 split of outer training indices for clean early stopping."""
    idx_arr = np.asarray(outer_train_idx, dtype=np.int64)
    inner_train_idx, inner_es_idx = train_test_split(
        idx_arr,
        test_size=es_size,
        stratify=y_arr[idx_arr],
        random_state=random_state,
    )
    return np.sort(inner_train_idx), np.sort(inner_es_idx)


def _extract_booster_gain_vectors(
    clf: xgb.XGBClassifier,
    feature_names: list[str],
    best_iteration: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return raw and normalized (gain, total_gain) vectors sliced to [:best_iteration + 1]."""
    booster = clf.get_booster()
    active_booster = booster[: best_iteration + 1]
    raw_gain_map = active_booster.get_score(importance_type="gain")
    raw_total_map = active_booster.get_score(importance_type="total_gain")

    raw_gain = np.array(
        [float(raw_gain_map.get(col, raw_gain_map.get(f"f{i}", 0.0))) for i, col in enumerate(feature_names)],
        dtype=np.float64,
    )
    raw_total = np.array(
        [float(raw_total_map.get(col, raw_total_map.get(f"f{i}", 0.0))) for i, col in enumerate(feature_names)],
        dtype=np.float64,
    )

    gain_sum = float(raw_gain.sum())
    total_sum = float(raw_total.sum())
    gain_share = raw_gain / gain_sum if gain_sum > 0.0 else np.zeros_like(raw_gain)
    total_share = raw_total / total_sum if total_sum > 0.0 else np.zeros_like(raw_total)
    return raw_gain, gain_share, raw_total, total_share


def fit_predict_xgb_fold(
    X: pd.DataFrame,
    y_arr: np.ndarray,
    fold_arr: np.ndarray,
    fold_idx: int,
    params: dict[str, object],
    *,
    inner_es_fraction: float = INNER_ES_FRACTION,
    seed: int = SEED,
    verbose_eval: bool = False,
    extract_importance: bool = True,
) -> dict[str, object]:
    """Train and evaluate one outer CV fold using a clean inner 90/10 early-stopping split."""
    t_fold_start = time.perf_counter()
    outer_val_idx = np.flatnonzero(fold_arr == fold_idx)
    outer_train_idx = np.flatnonzero(fold_arr != fold_idx)

    inner_train_idx, inner_es_idx = make_inner_early_stopping_split(
        outer_train_idx,
        y_arr,
        es_size=inner_es_fraction,
        random_state=seed,
    )

    # Strict isolation check: outer validation rows never enter inner train or early stopping
    if np.any(fold_arr[inner_train_idx] == fold_idx) or np.any(fold_arr[inner_es_idx] == fold_idx):
        raise AssertionError(f"Fold {fold_idx}: outer validation indices leaked into inner split.")
    if np.intersect1d(inner_train_idx, inner_es_idx).size > 0:
        raise AssertionError(f"Fold {fold_idx}: inner train and inner eval indices overlap.")

    X_tr = X.iloc[inner_train_idx]
    y_tr = y_arr[inner_train_idx]
    X_es = X.iloc[inner_es_idx]
    y_es = y_arr[inner_es_idx]

    clf = xgb.XGBClassifier(**params)
    t_fit_start = time.perf_counter()
    clf.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], verbose=verbose_eval)
    fit_seconds = float(time.perf_counter() - t_fit_start)

    del X_tr, y_tr, X_es, y_es
    gc.collect()

    best_iter = getattr(clf, "best_iteration", None)
    if best_iter is None:
        best_iter = int(clf.get_booster().num_boosted_rounds() - 1)
    else:
        best_iter = int(best_iter)

    X_val = X.iloc[outer_val_idx]
    y_val = y_arr[outer_val_idx]
    val_proba = clf.predict_proba(X_val)[:, 1].astype(np.float64)

    fold_roc = float(roc_auc_score(y_val, val_proba))
    fold_pr = float(average_precision_score(y_val, val_proba))

    importance_vectors = None
    if extract_importance:
        importance_vectors = _extract_booster_gain_vectors(clf, list(X.columns), best_iter)

    fold_seconds = float(time.perf_counter() - t_fold_start)
    metrics: dict[str, object] = {
        "fold": int(fold_idx),
        "n_outer_train": int(len(outer_train_idx)),
        "n_inner_train": int(len(inner_train_idx)),
        "n_inner_es": int(len(inner_es_idx)),
        "n_outer_val": int(len(outer_val_idx)),
        "best_iteration": int(best_iter),
        "n_trees_used": int(best_iter + 1),
        "roc_auc": fold_roc,
        "pr_auc": fold_pr,
        "fit_seconds": round(fit_seconds, 2),
        "fold_seconds": round(fold_seconds, 2),
    }

    del X_val, y_val, clf
    gc.collect()

    return {
        "outer_val_idx": outer_val_idx,
        "val_proba": val_proba,
        "metrics": metrics,
        "importance_vectors": importance_vectors,
    }


def evaluate_xgb_cv(
    X: pd.DataFrame,
    y: np.ndarray | pd.Series,
    fold_ids: np.ndarray,
    *,
    xgb_params: dict[str, object] | None = None,
    inner_es_fraction: float = INNER_ES_FRACTION,
    seed: int = SEED,
    leakage_auc_threshold: float | None = LEAKAGE_AUC_THRESHOLD,
    verbose_eval: bool = False,
) -> dict[str, object]:
    """Run clean early-stopped K-fold CV on X, y using exact positional fold_ids."""
    y_arr = np.asarray(y, dtype=np.int64)
    fold_arr = np.asarray(fold_ids)
    if len(X) != len(y_arr) or len(fold_arr) != len(y_arr):
        raise ValueError(
            f"Length mismatch: X={len(X)}, y={len(y_arr)}, fold_ids={len(fold_arr)}"
        )

    leaked = [col for col in DROP_COLS if col in X.columns]
    if leaked or "TARGET" in X.columns:
        raise AssertionError(f"Forbidden columns present in X: {leaked}")

    params = dict(DEFAULT_XGB_PARAMS)
    if xgb_params:
        params.update(xgb_params)
    params["random_state"] = seed

    unique_folds = sorted(int(v) for v in np.unique(fold_arr))
    n_splits = len(unique_folds)
    if unique_folds != list(range(n_splits)):
        raise ValueError(f"Expected contiguous fold IDs 0..{n_splits - 1}, got {unique_folds}")

    feature_names = list(X.columns)
    n_features = len(feature_names)
    oof_preds = np.full(len(y_arr), np.nan, dtype=np.float64)

    fold_metrics: list[dict[str, object]] = []
    fold_raw_gains = np.zeros((n_splits, n_features), dtype=np.float64)
    fold_gain_shares = np.zeros((n_splits, n_features), dtype=np.float64)
    fold_raw_total_gains = np.zeros((n_splits, n_features), dtype=np.float64)
    fold_total_gain_shares = np.zeros((n_splits, n_features), dtype=np.float64)

    for fold_idx in range(n_splits):
        fold_res = fit_predict_xgb_fold(
            X,
            y_arr,
            fold_arr,
            fold_idx,
            params,
            inner_es_fraction=inner_es_fraction,
            seed=seed,
            verbose_eval=verbose_eval,
            extract_importance=True,
        )
        outer_val_idx = fold_res["outer_val_idx"]
        val_proba = fold_res["val_proba"]
        fm = fold_res["metrics"]  # type: ignore[assignment]
        oof_preds[outer_val_idx] = val_proba

        raw_g, g_share, raw_tg, tg_share = fold_res["importance_vectors"]  # type: ignore[misc]
        fold_raw_gains[fold_idx] = raw_g
        fold_gain_shares[fold_idx] = g_share
        fold_raw_total_gains[fold_idx] = raw_tg
        fold_total_gain_shares[fold_idx] = tg_share

        fold_metrics.append(fm)
        best_iter = int(fm["best_iteration"])
        print(
            f"[Fold {fold_idx}/{n_splits - 1}] ROC-AUC={fm['roc_auc']:.4f} | PR-AUC={fm['pr_auc']:.4f} | "
            f"best_iter={best_iter} (trees={best_iter + 1}) | fit={fm['fit_seconds']:.1f}s | total={fm['fold_seconds']:.1f}s",
            flush=True,
        )

        del fold_res, val_proba
        gc.collect()

    if not np.all(np.isfinite(oof_preds)):
        raise AssertionError("OOF predictions contain NaN or infinite values.")
    if np.any((oof_preds < 0.0) | (oof_preds > 1.0)):
        raise AssertionError("OOF predictions fall outside [0, 1].")

    rocs = [float(m["roc_auc"]) for m in fold_metrics]
    prs = [float(m["pr_auc"]) for m in fold_metrics]
    best_iters = [int(m["best_iteration"]) for m in fold_metrics]

    cv_roc_mean = float(np.mean(rocs))
    cv_roc_std = float(np.std(rocs, ddof=1)) if n_splits > 1 else 0.0
    cv_pr_mean = float(np.mean(prs))
    cv_pr_std = float(np.std(prs, ddof=1)) if n_splits > 1 else 0.0

    oof_roc = float(roc_auc_score(y_arr, oof_preds))
    oof_pr = float(average_precision_score(y_arr, oof_preds))

    mean_gain_share = fold_gain_shares.mean(axis=0)
    std_gain_share = fold_gain_shares.std(axis=0, ddof=1) if n_splits > 1 else np.zeros(n_features)
    mean_total_gain_share = fold_total_gain_shares.mean(axis=0)
    std_total_gain_share = fold_total_gain_shares.std(axis=0, ddof=1) if n_splits > 1 else np.zeros(n_features)
    mean_raw_gain = fold_raw_gains.mean(axis=0)
    mean_raw_total_gain = fold_raw_total_gains.mean(axis=0)

    importance_records: list[dict[str, object]] = []
    for i, col in enumerate(feature_names):
        importance_records.append({
            "feature": col,
            "gain_share": float(mean_gain_share[i]),
            "gain_share_std": float(std_gain_share[i]),
            "total_gain_share": float(mean_total_gain_share[i]),
            "total_gain_share_std": float(std_total_gain_share[i]),
            "mean_gain": float(mean_raw_gain[i]),
            "mean_total_gain": float(mean_raw_total_gain[i]),
        })
    importance_records.sort(
        key=lambda r: (float(r["gain_share"]), float(r["total_gain_share"]), str(r["feature"])),
        reverse=True,
    )

    max_gain_share = max((float(r["gain_share"]) for r in importance_records), default=0.0)
    max_total_gain_share = max((float(r["total_gain_share"]) for r in importance_records), default=0.0)
    any_over_30pct = (max_gain_share > GAIN_DOMINANCE_THRESHOLD) or (max_total_gain_share > GAIN_DOMINANCE_THRESHOLD)

    if leakage_auc_threshold is not None and cv_roc_mean > leakage_auc_threshold:
        top10 = [(r["feature"], round(float(r["gain_share"]), 4)) for r in importance_records[:10]]
        print(f"LEAKAGE ALERT: Top 10 features by gain share: {top10}", flush=True)
        raise RuntimeError(
            f"Mean CV ROC-AUC {cv_roc_mean:.4f} exceeds {leakage_auc_threshold:.2f}; "
            "stop and investigate target leakage!"
        )

    return {
        "oof_preds": oof_preds,
        "fold_metrics": fold_metrics,
        "cv_roc_auc_mean": cv_roc_mean,
        "cv_roc_auc_std": cv_roc_std,
        "cv_pr_auc_mean": cv_pr_mean,
        "cv_pr_auc_std": cv_pr_std,
        "oof_roc_auc": oof_roc,
        "oof_pr_auc": oof_pr,
        "default_rate": float(y_arr.mean()),
        "mean_oof_pred": float(oof_preds.mean()),
        "best_iterations": best_iters,
        "best_iteration_mean": float(np.mean(best_iters)),
        "best_iteration_median": float(np.median(best_iters)),
        "best_iteration_std": float(np.std(best_iters, ddof=1)) if n_splits > 1 else 0.0,
        "importance_records": importance_records,
        "max_gain_share": float(max_gain_share),
        "max_total_gain_share": float(max_total_gain_share),
        "any_feature_over_30pct_gain": bool(any_over_30pct),
        "xgb_params": params,
    }


def compute_logreg_comparison(
    fold_metrics: list[dict[str, object]],
    logreg_summary_path: Path = DEFAULT_LOGREG_SUMMARY_PATH,
) -> dict[str, object]:
    """Compare per-fold XGBoost ROC-AUC and PR-AUC against saved Day 6 Logistic Regression."""
    with open(logreg_summary_path, encoding="utf-8") as f:
        lr_payload = json.load(f)

    lr_best = lr_payload["best_metrics"]
    lr_by_fold = {int(fm["fold"]): fm for fm in lr_best["fold_metrics"]}

    per_fold_deltas: list[dict[str, object]] = []
    roc_deltas: list[float] = []
    pr_deltas: list[float] = []
    for fm in fold_metrics:
        fold_id = int(fm["fold"])
        if fold_id not in lr_by_fold:
            raise KeyError(f"Fold {fold_id} missing from {logreg_summary_path}")
        lr_roc = float(lr_by_fold[fold_id]["roc_auc"])
        lr_pr = float(lr_by_fold[fold_id]["pr_auc"])
        xgb_roc = float(fm["roc_auc"])
        xgb_pr = float(fm["pr_auc"])
        roc_d = xgb_roc - lr_roc
        pr_d = xgb_pr - lr_pr
        fm["logreg_roc_auc"] = lr_roc
        fm["roc_auc_delta_vs_logreg"] = roc_d
        fm["logreg_pr_auc"] = lr_pr
        fm["pr_auc_delta_vs_logreg"] = pr_d
        roc_deltas.append(roc_d)
        pr_deltas.append(pr_d)
        per_fold_deltas.append({
            "fold": fold_id,
            "xgb_roc_auc": xgb_roc,
            "logreg_roc_auc": lr_roc,
            "roc_auc_delta": roc_d,
            "xgb_pr_auc": xgb_pr,
            "logreg_pr_auc": lr_pr,
            "pr_auc_delta": pr_d,
        })

    return {
        "logreg_cv_roc_auc_mean": float(lr_best["cv_roc_auc_mean"]),
        "logreg_cv_roc_auc_std": float(lr_best["cv_roc_auc_std"]),
        "logreg_cv_pr_auc_mean": float(lr_best["cv_pr_auc_mean"]),
        "logreg_cv_pr_auc_std": float(lr_best["cv_pr_auc_std"]),
        "per_fold": per_fold_deltas,
        "mean_roc_auc_delta": float(np.mean(roc_deltas)),
        "mean_pr_auc_delta": float(np.mean(pr_deltas)),
    }


def plot_feature_importance(
    importance_records: list[dict[str, object]],
    out_path: Path = DEFAULT_XGB_PLOT_PATH,
    top_n: int = 25,
) -> Path:
    """Save horizontal bar chart of top N features by 5-fold mean gain importance share."""
    top_rows = importance_records[:top_n]
    features = [str(r["feature"]) for r in top_rows][::-1]
    shares_pct = [float(r["gain_share"]) * 100.0 for r in top_rows][::-1]

    fig, ax = plt.subplots(figsize=(10.5, 8.5), facecolor="white")
    ax.set_facecolor("white")

    colors = ["#d62728" if s > (GAIN_DOMINANCE_THRESHOLD * 100.0) else "#2b5c8f" for s in shares_pct]
    bars = ax.barh(range(len(features)), shares_pct, color=colors, edgecolor="none", height=0.72)

    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, fontsize=9)
    ax.set_xlabel("Share of Total Gain Importance (%, 5-Fold Mean)", fontsize=10, fontweight="bold")
    ax.set_title(f"XGBoost Top {len(features)} Features by Average Gain Importance", fontsize=12, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    max_val = max(shares_pct) if shares_pct else 1.0
    ax.set_xlim(0.0, max(max_val * 1.18, 1.0))
    for bar, val in zip(bars, shares_pct):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#222222",
        )

    if any(s > (GAIN_DOMINANCE_THRESHOLD * 100.0) for s in shares_pct):
        ax.axvline(GAIN_DOMINANCE_THRESHOLD * 100.0, color="#d62728", linestyle=":", linewidth=1.2, label="30% Suspect Threshold")
        ax.legend(loc="lower right", frameon=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def log_xgb_to_mlflow(
    cv_results: dict[str, object],
    sanity: dict[str, object],
    logreg_cmp: dict[str, object] | None = None,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    total_runtime_seconds: float | None = None,
) -> str:
    """Log XGBoost params, per-fold metrics, mean metrics, and best_iterations to MLflow."""
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment(experiment_name)

    params = dict(cv_results["xgb_params"])  # type: ignore[arg-type]
    log_params_dict: dict[str, object] = {
        "model": "XGBClassifier",
        "n_splits": len(cv_results["fold_metrics"]),  # type: ignore[arg-type]
        "inner_es_fraction": INNER_ES_FRACTION,
        "seed": SEED,
        "n_rows": int(sanity["n_rows"]),
        "n_raw_features": int(sanity["n_raw_features"]),
        "n_num_features": int(sanity["n_num_features"]),
        "n_cat_features": int(sanity["n_cat_features"]),
        "best_iterations": json.dumps(cv_results["best_iterations"]),
    }
    for k, v in params.items():
        log_params_dict[k] = v

    metrics_dict: dict[str, float] = {
        "cv_roc_auc_mean": float(cv_results["cv_roc_auc_mean"]),
        "cv_roc_auc_std": float(cv_results["cv_roc_auc_std"]),
        "cv_pr_auc_mean": float(cv_results["cv_pr_auc_mean"]),
        "cv_pr_auc_std": float(cv_results["cv_pr_auc_std"]),
        "oof_roc_auc": float(cv_results["oof_roc_auc"]),
        "oof_pr_auc": float(cv_results["oof_pr_auc"]),
        "pr_auc_baseline": float(cv_results["default_rate"]),
        "mean_oof_pred": float(cv_results["mean_oof_pred"]),
        "best_iteration_mean": float(cv_results["best_iteration_mean"]),
        "best_iteration_median": float(cv_results["best_iteration_median"]),
        "best_iteration_std": float(cv_results["best_iteration_std"]),
        "max_gain_share": float(cv_results["max_gain_share"]),
        "max_total_gain_share": float(cv_results["max_total_gain_share"]),
    }
    if total_runtime_seconds is not None:
        metrics_dict["total_runtime_seconds"] = float(total_runtime_seconds)

    for fm in cv_results["fold_metrics"]:  # type: ignore[attr-defined]
        fid = int(fm["fold"])
        metrics_dict[f"fold_{fid}_roc_auc"] = float(fm["roc_auc"])
        metrics_dict[f"fold_{fid}_pr_auc"] = float(fm["pr_auc"])
        metrics_dict[f"fold_{fid}_best_iteration"] = float(fm["best_iteration"])
        metrics_dict[f"fold_{fid}_fit_seconds"] = float(fm["fit_seconds"])
        if "roc_auc_delta_vs_logreg" in fm:
            metrics_dict[f"fold_{fid}_roc_auc_delta_vs_logreg"] = float(fm["roc_auc_delta_vs_logreg"])
        if "pr_auc_delta_vs_logreg" in fm:
            metrics_dict[f"fold_{fid}_pr_auc_delta_vs_logreg"] = float(fm["pr_auc_delta_vs_logreg"])

    if logreg_cmp is not None:
        metrics_dict["mean_roc_auc_delta_vs_logreg"] = float(logreg_cmp["mean_roc_auc_delta"])
        metrics_dict["mean_pr_auc_delta_vs_logreg"] = float(logreg_cmp["mean_pr_auc_delta"])

    with mlflow.start_run(run_name="xgb_hist_5fold_clean_es") as run:
        mlflow.log_params(log_params_dict)
        mlflow.log_metrics(metrics_dict)
        return str(run.info.run_id)


def run_xgb_cv(
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    folds_path: Path = DEFAULT_FOLDS_PATH,
    logreg_summary_path: Path = DEFAULT_LOGREG_SUMMARY_PATH,
    categories_out: Path = DEFAULT_CATEGORIES_OUT_PATH,
    oof_out: Path = DEFAULT_OOF_XGB_PATH,
    importance_out: Path = DEFAULT_XGB_IMPORTANCE_PATH,
    summary_out: Path = DEFAULT_XGB_SUMMARY_PATH,
    plot_out: Path = DEFAULT_XGB_PLOT_PATH,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    *,
    xgb_params: dict[str, object] | None = None,
    leakage_auc_threshold: float | None = LEAKAGE_AUC_THRESHOLD,
) -> dict[str, object]:
    """End-to-end Day 7 XGBoost 5-fold CV training, evaluation, plotting, and logging."""
    t_start = time.perf_counter()

    if not folds_path.exists():
        raise FileNotFoundError(f"Expected Day 4 CV folds at {folds_path}")

    X, y, num_cols, cat_cols = load_train_X_y(features_train_path)
    fold_ids = np.load(folds_path)
    if len(fold_ids) != len(y):
        raise AssertionError(f"Fold array length {len(fold_ids)} != train rows {len(y)}")

    # Fit categorical vocabularies once from the training table (no statistics)
    categories_map = fit_categories(X, cat_cols=cat_cols)
    X = apply_categories(X, categories_map, inplace=True)
    save_categories(categories_map, categories_out)
    gc.collect()

    sanity = {
        "n_rows": int(len(X)),
        "n_raw_features": int(X.shape[1]),
        "n_num_features": len(num_cols),
        "n_cat_features": len(cat_cols),
        "cat_cols": cat_cols,
        "drop_cols_verified_absent": all(c not in X.columns for c in DROP_COLS),
        "target_verified_absent": "TARGET" not in X.columns,
        "default_rate": float(y.mean()),
        "x_memory_mb": round(float(X.memory_usage(deep=True).sum()) / (1024.0 ** 2), 2),
    }
    print("=== Day 7 XGBoost Sanity & Leakage Pre-Checks ===", flush=True)
    print(f"Train rows            : {sanity['n_rows']:,}", flush=True)
    print(f"Model matrix features : {sanity['n_raw_features']} ({sanity['n_num_features']} numeric float32, {sanity['n_cat_features']} categorical)", flush=True)
    print(f"DROP_COLS & TARGET    : verified absent ({sanity['drop_cols_verified_absent'] and sanity['target_verified_absent']})", flush=True)
    print(f"X memory footprint    : {sanity['x_memory_mb']:.2f} MB", flush=True)
    print(f"Categories saved      : {categories_out}", flush=True)

    cv_results = evaluate_xgb_cv(
        X,
        y,
        fold_ids,
        xgb_params=xgb_params,
        inner_es_fraction=INNER_ES_FRACTION,
        seed=SEED,
        leakage_auc_threshold=leakage_auc_threshold,
        verbose_eval=False,
    )

    del X, y
    gc.collect()

    oof_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(oof_out, cv_results["oof_preds"])

    logreg_cmp = compute_logreg_comparison(cv_results["fold_metrics"], logreg_summary_path)  # type: ignore[arg-type]

    importance_payload = {
        "top_25": cv_results["importance_records"][:25],  # type: ignore[index]
        "max_gain_share": cv_results["max_gain_share"],
        "max_total_gain_share": cv_results["max_total_gain_share"],
        "any_feature_over_30pct_gain": cv_results["any_feature_over_30pct_gain"],
        "all_features": cv_results["importance_records"],
    }
    importance_out.parent.mkdir(parents=True, exist_ok=True)
    with open(importance_out, "w", encoding="utf-8") as f:
        json.dump(importance_payload, f, indent=2)

    plot_feature_importance(cv_results["importance_records"], out_path=plot_out, top_n=25)  # type: ignore[arg-type]

    total_runtime = float(time.perf_counter() - t_start)
    peak_rss_mb = _get_peak_rss_mb()

    mlflow_run_id = log_xgb_to_mlflow(
        cv_results,
        sanity,
        logreg_cmp=logreg_cmp,
        mlruns_dir=mlruns_dir,
        total_runtime_seconds=total_runtime,
    )

    summary_payload = {
        "model": "XGBoost",
        "params": cv_results["xgb_params"],
        "seed": SEED,
        "n_splits": len(cv_results["fold_metrics"]),  # type: ignore[arg-type]
        "inner_es_fraction": INNER_ES_FRACTION,
        "n_rows": sanity["n_rows"],
        "n_raw_features": sanity["n_raw_features"],
        "n_num_features": sanity["n_num_features"],
        "n_cat_features": sanity["n_cat_features"],
        "cat_cols": sanity["cat_cols"],
        "x_memory_mb": sanity["x_memory_mb"],
        "pr_auc_baseline": cv_results["default_rate"],
        "mean_oof_pred": cv_results["mean_oof_pred"],
        "cv_roc_auc_mean": cv_results["cv_roc_auc_mean"],
        "cv_roc_auc_std": cv_results["cv_roc_auc_std"],
        "cv_pr_auc_mean": cv_results["cv_pr_auc_mean"],
        "cv_pr_auc_std": cv_results["cv_pr_auc_std"],
        "oof_roc_auc": cv_results["oof_roc_auc"],
        "oof_pr_auc": cv_results["oof_pr_auc"],
        "best_iterations": cv_results["best_iterations"],
        "best_iteration_mean": cv_results["best_iteration_mean"],
        "best_iteration_median": cv_results["best_iteration_median"],
        "best_iteration_std": cv_results["best_iteration_std"],
        "fold_metrics": cv_results["fold_metrics"],
        "paired_comparison_vs_logreg": logreg_cmp,
        "leakage_checks": {
            "drop_cols_verified_absent": sanity["drop_cols_verified_absent"],
            "target_verified_absent": sanity["target_verified_absent"],
            "cv_roc_auc_threshold": leakage_auc_threshold,
            "cv_roc_auc_above_threshold": bool(
                leakage_auc_threshold is not None and float(cv_results["cv_roc_auc_mean"]) > leakage_auc_threshold
            ),
            "max_gain_share": cv_results["max_gain_share"],
            "max_total_gain_share": cv_results["max_total_gain_share"],
            "any_feature_over_30pct_gain": cv_results["any_feature_over_30pct_gain"],
        },
        "top_25_features": cv_results["importance_records"][:25],  # type: ignore[index]
        "mlflow_experiment": MLFLOW_EXPERIMENT_NAME,
        "mlflow_run_id": mlflow_run_id,
        "runtime_seconds": round(total_runtime, 2),
        "peak_rss_mb": round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 5-fold CV XGBoost model on data/features_train.parquet.")
    parser.add_argument("--features-train-path", type=Path, default=DEFAULT_FEATURES_TRAIN_PATH)
    parser.add_argument("--folds-path", type=Path, default=DEFAULT_FOLDS_PATH)
    parser.add_argument("--logreg-summary-path", type=Path, default=DEFAULT_LOGREG_SUMMARY_PATH)
    parser.add_argument("--categories-out", type=Path, default=DEFAULT_CATEGORIES_OUT_PATH)
    parser.add_argument("--oof-out", type=Path, default=DEFAULT_OOF_XGB_PATH)
    parser.add_argument("--importance-out", type=Path, default=DEFAULT_XGB_IMPORTANCE_PATH)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_XGB_SUMMARY_PATH)
    parser.add_argument("--plot-out", type=Path, default=DEFAULT_XGB_PLOT_PATH)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_xgb_cv(
        features_train_path=args.features_train_path,
        folds_path=args.folds_path,
        logreg_summary_path=args.logreg_summary_path,
        categories_out=args.categories_out,
        oof_out=args.oof_out,
        importance_out=args.importance_out,
        summary_out=args.summary_out,
        plot_out=args.plot_out,
        mlruns_dir=args.mlruns_dir,
    )

    cmp_lr = summary["paired_comparison_vs_logreg"]
    print("\n=== Day 7 XGBoost 5-Fold CV Summary ===", flush=True)
    print(f"Mean CV ROC-AUC : {summary['cv_roc_auc_mean']:.4f} +/- {summary['cv_roc_auc_std']:.4f}", flush=True)
    print(f"Mean CV PR-AUC  : {summary['cv_pr_auc_mean']:.4f} +/- {summary['cv_pr_auc_std']:.4f}", flush=True)
    print(f"Overall OOF     : ROC-AUC = {summary['oof_roc_auc']:.4f} | PR-AUC = {summary['oof_pr_auc']:.4f}", flush=True)
    print(f"Mean OOF pred   : {summary['mean_oof_pred']:.6f} (train default rate = {summary['pr_auc_baseline']:.6f})", flush=True)
    print(
        f"best_iteration  : {summary['best_iterations']} | mean = {summary['best_iteration_mean']:.1f} | "
        f"median = {summary['best_iteration_median']:.1f}",
        flush=True,
    )

    print("\n=== Paired Comparison vs Logistic Regression (All Tables) ===", flush=True)
    for row in cmp_lr["per_fold"]:  # type: ignore[index]
        print(
            f"  Fold {row['fold']}: XGB={row['xgb_roc_auc']:.4f} vs LR={row['logreg_roc_auc']:.4f} "
            f"(delta={row['roc_auc_delta']:+.4f}) | PR delta={row['pr_auc_delta']:+.4f}",
            flush=True,
        )
    print(
        f"Mean ROC-AUC delta vs LR : {cmp_lr['mean_roc_auc_delta']:+.4f} "
        f"({cmp_lr['logreg_cv_roc_auc_mean']:.4f} -> {summary['cv_roc_auc_mean']:.4f})",
        flush=True,
    )
    print(
        f"Mean PR-AUC  delta vs LR : {cmp_lr['mean_pr_auc_delta']:+.4f} "
        f"({cmp_lr['logreg_cv_pr_auc_mean']:.4f} -> {summary['cv_pr_auc_mean']:.4f})",
        flush=True,
    )
    if float(cmp_lr["mean_roc_auc_delta"]) < 0.0:
        print(
            "WARNING: XGBoost mean CV ROC-AUC is LOWER than Logistic Regression! Investigate categoricals, inner split, and learning rate.",
            flush=True,
        )

    print("\n=== Top 25 Features (5-Fold Average Gain Importance) ===", flush=True)
    for rank, row in enumerate(summary["top_25_features"], start=1):  # type: ignore[arg-type]
        print(
            f"  {rank:2d}. {row['feature']:30s} | gain_share={row['gain_share']:.4f} ({row['gain_share']*100:5.2f}%) "
            f"| total_gain_share={row['total_gain_share']:.4f} ({row['total_gain_share']*100:5.2f}%)",
            flush=True,
        )

    lc = summary["leakage_checks"]
    print("\n=== Post-Fit Leakage Checks ===", flush=True)
    print(
        f"Max single-feature gain share : {lc['max_gain_share']:.4f} (avg gain) / "
        f"{lc['max_total_gain_share']:.4f} (total gain) | >30% suspect: {lc['any_feature_over_30pct_gain']}",
        flush=True,
    )
    print(
        f"Saved artifacts : {args.categories_out}, {args.oof_out}, {args.importance_out}, "
        f"{args.summary_out}, {args.plot_out}, MLflow ({args.mlruns_dir})",
        flush=True,
    )
    print(
        f"Total runtime   : {summary['runtime_seconds']:.1f}s | Peak RSS: {summary['peak_rss_mb']} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
