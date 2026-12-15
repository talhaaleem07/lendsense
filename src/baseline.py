"""Leakage-safe 5-fold CV Logistic Regression baseline for LendSense (Day 4).

Reads only data/train.parquet (data/test.parquet remains locked until Day 11),
applies stateless ratio features, drops DROP_COLS, fits imputation/scaling/OHE
strictly inside each CV training fold, selects regularization C via mean CV
ROC-AUC, saves reproducible folds and OOF probabilities, and logs to MLflow.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
import warnings
from pathlib import Path

# MLflow 3.x requires explicit opt-in for local ./mlruns file-store tracking
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    DEFAULT_BUREAU_OUT_PATH,
    DEFAULT_FEATURES_TRAIN_PATH,
    DROP_COLS,
    RATIO_COLS,
    downcast_floats,
    get_X_y,
)

SEED = 42
N_SPLITS = 5
C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0)
BUREAU_C = 0.1
MAX_ITER = 1000
MIN_CAT_FREQUENCY = 200
LEAKAGE_AUC_THRESHOLD = 0.80
UNIVARIATE_LEAKAGE_THRESHOLD = 0.75

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "train.parquet"
DEFAULT_FOLDS_PATH = PROJECT_ROOT / "models" / "cv_folds.npy"
DEFAULT_OOF_PATH = PROJECT_ROOT / "models" / "oof_logreg.npy"
DEFAULT_OOF_BUREAU_PATH = PROJECT_ROOT / "models" / "oof_logreg_bureau.npy"
DEFAULT_OOF_FULL_PATH = PROJECT_ROOT / "models" / "oof_logreg_full.npy"
DEFAULT_META_PATH = PROJECT_ROOT / "models" / "logreg_summary.json"
DEFAULT_BUREAU_META_PATH = PROJECT_ROOT / "models" / "logreg_bureau_summary.json"
DEFAULT_FULL_META_PATH = PROJECT_ROOT / "models" / "logreg_full_summary.json"
DEFAULT_MLRUNS_DIR = PROJECT_ROOT / "mlruns"


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Partition feature columns into numeric and categorical names (pandas 2/3 safe)."""
    cat_cols = X.select_dtypes(include=["object", "string", "str", "category"]).columns.tolist()
    num_cols = [col for col in X.columns if col not in cat_cols]
    return num_cols, cat_cols


def build_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    min_frequency: int = MIN_CAT_FREQUENCY,
) -> ColumnTransformer:
    """Create fold-fit ColumnTransformer: median+indicator+scaler & freq-capped OHE."""
    transformers = []
    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=True,
                ),
            ),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, sparse_threshold=0.3)


def build_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    C: float = 0.1,
    min_frequency: int = MIN_CAT_FREQUENCY,
) -> Pipeline:
    """Create complete leakage-safe preprocessing + LogisticRegression Pipeline."""
    pre = build_preprocessor(num_cols, cat_cols, min_frequency=min_frequency)
    clf = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=MAX_ITER,
        class_weight=None,
        random_state=SEED,
    )
    return Pipeline([("preprocessor", pre), ("classifier", clf)])


def make_cv_folds(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> np.ndarray:
    """Generate positional stratified fold assignments [0..n_splits-1] for train rows."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.empty(len(y), dtype=np.int8)
    for fold_idx, (_, val_idx) in enumerate(skf.split(X, y)):
        fold_ids[val_idx] = fold_idx
    return fold_ids


def run_sanity_checks(X: pd.DataFrame, y: pd.Series) -> dict[str, object]:
    """Verify fairness exclusions, target isolation, and ratio-feature numeric hygiene."""
    leaked_cols = [col for col in DROP_COLS if col in X.columns]
    if leaked_cols:
        raise AssertionError(f"DROP_COLS leaked into model matrix X: {leaked_cols}")
    if "TARGET" in X.columns:
        raise AssertionError("TARGET found inside model matrix X.")

    ratio_stats: dict[str, dict[str, int]] = {}
    for col in RATIO_COLS:
        vals = X[col].to_numpy(dtype=np.float64, copy=False)
        n_inf = int(np.isinf(vals).sum())
        n_miss = int(np.isnan(vals).sum())
        if n_inf > 0:
            raise AssertionError(f"Ratio column {col} contains {n_inf} inf values.")
        ratio_stats[col] = {"missing_count": n_miss, "inf_count": n_inf}

    num_cols, cat_cols = split_feature_types(X)
    return {
        "n_rows": int(len(X)),
        "n_raw_features": int(X.shape[1]),
        "n_num_features": len(num_cols),
        "n_cat_features": len(cat_cols),
        "default_rate": float(y.mean()),
        "drop_cols_verified_absent": True,
        "ratio_stats": ratio_stats,
    }


def evaluate_cv(
    X: pd.DataFrame,
    y: pd.Series,
    fold_ids: np.ndarray,
    c_grid: tuple[float, ...] = C_GRID,
) -> dict[str, object]:
    """Evaluate candidate C values using identical 5-fold CV (n_jobs=1, fold-fit only)."""
    num_cols, cat_cols = split_feature_types(X)
    y_arr = y.to_numpy(dtype=np.int64, copy=False)
    n_splits = int(fold_ids.max()) + 1

    oof_by_c = {c_val: np.zeros(len(y_arr), dtype=np.float64) for c_val in c_grid}
    fold_metrics_by_c: dict[float, list[dict[str, float]]] = {c_val: [] for c_val in c_grid}
    encoded_counts: list[int] = []
    convergence_warnings = 0

    for fold_idx in range(n_splits):
        val_mask = fold_ids == fold_idx
        train_mask = ~val_mask

        # Fit preprocessing strictly on the training fold; identical across C values in this fold
        pre = build_preprocessor(num_cols, cat_cols)
        Z_train = pre.fit_transform(X.iloc[train_mask], y_arr[train_mask])
        Z_val = pre.transform(X.iloc[val_mask])
        encoded_counts.append(int(Z_train.shape[1]))

        y_train = y_arr[train_mask]
        y_val = y_arr[val_mask]

        for c_val in c_grid:
            clf = LogisticRegression(
                C=c_val,
                solver="lbfgs",
                max_iter=MAX_ITER,
                class_weight=None,
                random_state=SEED,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit(Z_train, y_train)
                if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                    convergence_warnings += 1

            val_proba = clf.predict_proba(Z_val)[:, 1]
            oof_by_c[c_val][val_mask] = val_proba

            fold_roc = float(roc_auc_score(y_val, val_proba))
            fold_pr = float(average_precision_score(y_val, val_proba))
            fold_metrics_by_c[c_val].append({
                "fold": int(fold_idx),
                "roc_auc": fold_roc,
                "pr_auc": fold_pr,
                "n_iter": int(clf.n_iter_[0]),
            })
            del clf

        del Z_train, Z_val, pre
        gc.collect()

    if convergence_warnings > 0:
        raise RuntimeError(f"Detected {convergence_warnings} ConvergenceWarning(s) during LogisticRegression fit.")

    summary_by_c: list[dict[str, object]] = []
    for c_val in c_grid:
        rocs = [m["roc_auc"] for m in fold_metrics_by_c[c_val]]
        prs = [m["pr_auc"] for m in fold_metrics_by_c[c_val]]
        oof_p = oof_by_c[c_val]
        summary_by_c.append({
            "C": float(c_val),
            "cv_roc_auc_mean": float(np.mean(rocs)),
            "cv_roc_auc_std": float(np.std(rocs, ddof=1)),
            "cv_pr_auc_mean": float(np.mean(prs)),
            "cv_pr_auc_std": float(np.std(prs, ddof=1)),
            "oof_roc_auc": float(roc_auc_score(y_arr, oof_p)),
            "oof_pr_auc": float(average_precision_score(y_arr, oof_p)),
            "fold_metrics": fold_metrics_by_c[c_val],
        })

    # Choose C strictly by highest mean 5-fold CV ROC-AUC
    best_entry = max(summary_by_c, key=lambda d: float(d["cv_roc_auc_mean"]))
    best_c = float(best_entry["C"])
    if float(best_entry["cv_roc_auc_mean"]) > LEAKAGE_AUC_THRESHOLD:
        raise RuntimeError(
            f"Mean CV ROC-AUC {best_entry['cv_roc_auc_mean']:.4f} > {LEAKAGE_AUC_THRESHOLD:.2f}; "
            "stop and investigate target leakage!"
        )

    return {
        "best_C": best_c,
        "best_summary": best_entry,
        "all_candidates": summary_by_c,
        "oof_best": oof_by_c[best_c],
        "encoded_feature_counts": encoded_counts,
        "n_encoded_features_mean": int(round(float(np.mean(encoded_counts)))),
        "convergence_warnings": convergence_warnings,
    }


def compute_prefix_univariate_aucs(
    X: pd.DataFrame,
    y: pd.Series,
    prefixes: tuple[str, ...],
) -> list[dict[str, object]]:
    """Compute oriented univariate ROC-AUC (>= 0.5) and coverage for features matching prefixes."""
    target_cols = [col for col in X.columns if col.startswith(prefixes)]
    y_arr = y.to_numpy(dtype=np.int64, copy=False)
    records: list[dict[str, object]] = []

    for col in target_cols:
        vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        coverage = float(valid.mean())
        n_valid = int(valid.sum())
        if n_valid < 50 or np.unique(y_arr[valid]).size < 2 or np.unique(vals[valid]).size < 2:
            auc = float("nan")
            direction = "constant_or_insufficient"
        else:
            raw_auc = float(roc_auc_score(y_arr[valid], vals[valid]))
            if raw_auc < 0.5:
                auc = 1.0 - raw_auc
                direction = "higher -> lower risk (-)"
            else:
                auc = raw_auc
                direction = "higher -> higher risk (+)"
        if np.isfinite(auc) and auc > UNIVARIATE_LEAKAGE_THRESHOLD:
            raise RuntimeError(
                f"Feature {col} has univariate ROC-AUC {auc:.4f} > {UNIVARIATE_LEAKAGE_THRESHOLD:.2f}; "
                "stop and investigate leakage!"
            )
        records.append({
            "feature": col,
            "univariate_auc": round(auc, 6) if np.isfinite(auc) else None,
            "coverage": round(coverage, 6),
            "n_valid": n_valid,
            "direction": direction,
        })

    records.sort(key=lambda r: float(r["univariate_auc"] or 0.0), reverse=True)
    return records


def compute_bureau_univariate_aucs(
    X: pd.DataFrame,
    y: pd.Series,
) -> list[dict[str, object]]:
    """Compute oriented univariate ROC-AUC (>= 0.5) and coverage for every BU_ feature."""
    return compute_prefix_univariate_aucs(X, y, prefixes=("BU_",))


def log_to_mlflow(
    cv_results: dict[str, object],
    sanity: dict[str, object],
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    *,
    bureau: bool = False,
    full_features: bool = False,
    delta_metrics: dict[str, float] | None = None,
) -> None:
    """Log candidate C evaluations and selected baseline run to local ./mlruns."""
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment("lendsense-day4-baseline")

    best_c = float(cv_results["best_C"])
    n_enc = int(cv_results["n_encoded_features_mean"])
    pr_baseline = float(sanity["default_rate"])
    feature_tag = "full" if full_features else ("bureau" if bureau else "base")

    for cand in cv_results["all_candidates"]:  # type: ignore[union-attr]
        c_val = float(cand["C"])
        is_best = c_val == best_c
        run_name = f"logreg_{feature_tag}_C_{c_val}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "model": "LogisticRegression",
                "solver": "lbfgs",
                "C": c_val,
                "class_weight": "None",
                "features": feature_tag,
                "bureau": str(bureau or full_features).lower(),
                "n_splits": N_SPLITS,
                "seed": SEED,
                "min_cat_frequency": MIN_CAT_FREQUENCY,
                "n_raw_features": int(sanity["n_raw_features"]),
                "n_encoded_features": n_enc,
                "selected": is_best,
            })
            metrics_payload = {
                "cv_roc_auc_mean": float(cand["cv_roc_auc_mean"]),
                "cv_roc_auc_std": float(cand["cv_roc_auc_std"]),
                "cv_pr_auc_mean": float(cand["cv_pr_auc_mean"]),
                "cv_pr_auc_std": float(cand["cv_pr_auc_std"]),
                "oof_roc_auc": float(cand["oof_roc_auc"]),
                "oof_pr_auc": float(cand["oof_pr_auc"]),
                "pr_auc_baseline": pr_baseline,
            }
            if delta_metrics:
                metrics_payload.update(delta_metrics)
            mlflow.log_metrics(metrics_payload)


def _load_baseline_reference(meta_path: Path = DEFAULT_META_PATH) -> tuple[float, float]:
    """Read prior benchmark ROC-AUC and PR-AUC reference from a summary JSON."""
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            payload = json.load(f)
        best = payload["best_metrics"]
        return float(best["cv_roc_auc_mean"]), float(best["cv_pr_auc_mean"])
    if meta_path == DEFAULT_BUREAU_META_PATH:
        return 0.7503, 0.2312
    return 0.7454, 0.2246


def run_baseline(
    train_path: Path = DEFAULT_TRAIN_PATH,
    folds_out: Path = DEFAULT_FOLDS_PATH,
    oof_out: Path | None = None,
    meta_out: Path | None = None,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    *,
    use_bureau: bool = False,
    use_full: bool = False,
    bureau_path: Path = DEFAULT_BUREAU_OUT_PATH,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    c_grid: tuple[float, ...] | None = None,
) -> dict[str, object]:
    """End-to-end runner on train parquet with base, bureau, or full Day 6 features."""
    t_start = time.perf_counter()

    if use_full and use_bureau:
        raise ValueError("Specify at most one of use_bureau or use_full.")

    if oof_out is None:
        oof_out = DEFAULT_OOF_FULL_PATH if use_full else (DEFAULT_OOF_BUREAU_PATH if use_bureau else DEFAULT_OOF_PATH)
    if meta_out is None:
        meta_out = DEFAULT_FULL_META_PATH if use_full else (DEFAULT_BUREAU_META_PATH if use_bureau else DEFAULT_META_PATH)
    if c_grid is None:
        c_grid = (BUREAU_C,) if (use_bureau or use_full) else C_GRID

    # Load only the training feature matrix (data/test.parquet and features_test are never touched)
    if use_full:
        train_df = pd.read_parquet(features_train_path)
        bureau_df = None
    else:
        train_df = pd.read_parquet(train_path)
        bureau_df = pd.read_parquet(bureau_path) if use_bureau else None

    X, y = get_X_y(train_df, bureau_features=bureau_df)
    del train_df, bureau_df
    gc.collect()

    X = downcast_floats(X)
    sanity = run_sanity_checks(X, y)

    if use_bureau or use_full:
        if not folds_out.exists():
            raise FileNotFoundError(f"Expected saved Day 4 CV folds at {folds_out}")
        fold_ids = np.load(folds_out)
        if len(fold_ids) != len(y):
            raise AssertionError(f"Fold array length {len(fold_ids)} != train rows {len(y)}")
        if use_full:
            new_aucs = compute_prefix_univariate_aucs(
                X, y, prefixes=("PA_", "INS_", "POS_", "CC_", "HAS_PA", "HAS_INS", "HAS_POS", "HAS_CC")
            )
            coverage_summary = {
                c: float(X[c].mean())
                for c in ("BU_HAS_BUREAU", "HAS_PA", "HAS_INS", "HAS_POS", "HAS_CC")
                if c in X.columns
            }
            bureau_coverage = coverage_summary.get("BU_HAS_BUREAU")
        else:
            new_aucs = compute_bureau_univariate_aucs(X, y)
            bureau_coverage = float(X["BU_HAS_BUREAU"].mean()) if "BU_HAS_BUREAU" in X.columns else None
            coverage_summary = {"BU_HAS_BUREAU": bureau_coverage} if bureau_coverage is not None else {}
    else:
        fold_ids = make_cv_folds(X, y, n_splits=N_SPLITS, seed=SEED)
        folds_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(folds_out, fold_ids)
        new_aucs = []
        bureau_coverage = None
        coverage_summary = {}

    cv_results = evaluate_cv(X, y, fold_ids, c_grid=c_grid)

    oof_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(oof_out, cv_results["oof_best"])

    elapsed_s = float(time.perf_counter() - t_start)

    delta_metrics: dict[str, float] | None = None
    if use_full:
        base_roc, base_pr = _load_baseline_reference(DEFAULT_BUREAU_META_PATH)
        best_s = cv_results["best_summary"]
        delta_metrics = {
            "prev_roc_auc": base_roc,
            "prev_pr_auc": base_pr,
            "delta_roc_auc": float(best_s["cv_roc_auc_mean"]) - base_roc,
            "delta_pr_auc": float(best_s["cv_pr_auc_mean"]) - base_pr,
        }
    elif use_bureau:
        base_roc, base_pr = _load_baseline_reference(DEFAULT_META_PATH)
        best_s = cv_results["best_summary"]
        delta_metrics = {
            "baseline_roc_auc": base_roc,
            "baseline_pr_auc": base_pr,
            "delta_roc_auc": float(best_s["cv_roc_auc_mean"]) - base_roc,
            "delta_pr_auc": float(best_s["cv_pr_auc_mean"]) - base_pr,
        }

    model_label = (
        "LogisticRegression + all tables"
        if use_full
        else ("LogisticRegression + bureau" if use_bureau else "LogisticRegression")
    )
    summary_payload = {
        "model": model_label,
        "bureau": use_bureau,
        "full_features": use_full,
        "solver": "lbfgs",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "chosen_C": float(cv_results["best_C"]),
        "n_rows": int(sanity["n_rows"]),
        "n_raw_features": int(sanity["n_raw_features"]),
        "encoded_feature_counts_per_fold": cv_results["encoded_feature_counts"],
        "n_encoded_features_mean": int(cv_results["n_encoded_features_mean"]),
        "pr_auc_baseline": float(sanity["default_rate"]),
        "best_metrics": cv_results["best_summary"],
        "all_candidates": cv_results["all_candidates"],
        "ratio_stats": sanity["ratio_stats"],
        "bureau_coverage": bureau_coverage,
        "coverage_summary": coverage_summary,
        "new_feature_univariate_aucs": new_aucs,
        "delta_vs_prev": delta_metrics,
        "runtime_seconds": round(elapsed_s, 2),
    }
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    log_to_mlflow(
        cv_results,
        sanity,
        mlruns_dir=mlruns_dir,
        bureau=use_bureau,
        full_features=use_full,
        delta_metrics=delta_metrics,
    )
    return summary_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 5-fold CV Logistic Regression baseline on train parquet.")
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--bureau", action="store_true", help="Include Day 5 credit-bureau features (C=0.1 only).")
    parser.add_argument("--full", action="store_true", help="Run on full Day 6 data/features_train.parquet (C=0.1 only).")
    parser.add_argument("--bureau-path", type=Path, default=DEFAULT_BUREAU_OUT_PATH)
    parser.add_argument("--features-train-path", type=Path, default=DEFAULT_FEATURES_TRAIN_PATH)
    parser.add_argument("--folds-out", type=Path, default=DEFAULT_FOLDS_PATH)
    parser.add_argument("--oof-out", type=Path, default=None)
    parser.add_argument("--meta-out", type=Path, default=None)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_baseline(
        train_path=args.train_path,
        folds_out=args.folds_out,
        oof_out=args.oof_out,
        meta_out=args.meta_out,
        mlruns_dir=args.mlruns_dir,
        use_bureau=args.bureau,
        use_full=args.full,
        bureau_path=args.bureau_path,
        features_train_path=args.features_train_path,
    )

    tag = "Day 6 (Full Features)" if args.full else ("Day 5 (+ Bureau)" if args.bureau else "Day 4")
    print(f"=== {tag} Sanity & Leakage Checks ===")
    print(f"Train rows            : {summary['n_rows']:,}")
    print(f"Raw model features X  : {summary['n_raw_features']} (DROP_COLS & TARGET verified absent)")
    print(f"Encoded cols per fold : {summary['encoded_feature_counts_per_fold']}")
    if summary.get("coverage_summary"):
        print("Train table coverage  :")
        for key, val in summary["coverage_summary"].items():  # type: ignore[union-attr]
            print(f"  {key:15s}: {val:.2%}")
    print("Ratio feature stats   :")
    for r_col, st in summary["ratio_stats"].items():  # type: ignore[union-attr]
        print(f"  {r_col:16s} -> missing={st['missing_count']:,}, inf={st['inf_count']}")

    if summary.get("new_feature_univariate_aucs"):
        top_n = 15 if args.full else 10
        print(f"\n=== Top {top_n} New Features by Univariate ROC-AUC (Non-Null Rows) ===")
        for row in summary["new_feature_univariate_aucs"][:top_n]:  # type: ignore[index]
            auc_str = f"{row['univariate_auc']:.4f}" if row["univariate_auc"] is not None else "   NaN"
            print(
                f"  {row['feature']:26s} | AUC={auc_str} | "
                f"cov={row['coverage']:.1%} | {row['direction']}"
            )

    if len(summary["all_candidates"]) > 1:  # type: ignore[arg-type]
        print("\n=== Regularization C Comparison (5-Fold CV) ===")
        for cand in summary["all_candidates"]:  # type: ignore[union-attr]
            print(
                f"  C={cand['C']:<4} | ROC-AUC = {cand['cv_roc_auc_mean']:.4f} +/- {cand['cv_roc_auc_std']:.4f} "
                f"| PR-AUC = {cand['cv_pr_auc_mean']:.4f} +/- {cand['cv_pr_auc_std']:.4f} "
                f"| OOF ROC = {cand['oof_roc_auc']:.4f}"
            )

    best = summary["best_metrics"]
    print(f"\n=== Chosen Model: {summary['model']} (C={summary['chosen_C']}, solver=lbfgs, n_jobs=1) ===")
    print(f"PR-AUC random baseline (= default rate): {summary['pr_auc_baseline']:.4f}")
    for fm in best["fold_metrics"]:  # type: ignore[index]
        print(
            f"  Fold {fm['fold']}: ROC-AUC = {fm['roc_auc']:.4f} | "
            f"PR-AUC = {fm['pr_auc']:.4f} | n_iter = {fm['n_iter']}"
        )
    print(f"Mean CV ROC-AUC : {best['cv_roc_auc_mean']:.4f} +/- {best['cv_roc_auc_std']:.4f}")
    print(f"Mean CV PR-AUC  : {best['cv_pr_auc_mean']:.4f} +/- {best['cv_pr_auc_std']:.4f}")
    print(f"Overall OOF     : ROC-AUC = {best['oof_roc_auc']:.4f} | PR-AUC = {best['oof_pr_auc']:.4f}")
    if summary.get("delta_vs_prev"):
        d = summary["delta_vs_prev"]
        prev_label = "Day 5" if args.full else "Day 4"
        prev_roc = d.get("prev_roc_auc", d.get("baseline_roc_auc"))
        prev_pr = d.get("prev_pr_auc", d.get("baseline_pr_auc"))
        print(
            f"Delta vs {prev_label}  : ROC-AUC {d['delta_roc_auc']:+.4f} "
            f"({prev_roc:.4f} -> {best['cv_roc_auc_mean']:.4f}) | "
            f"PR-AUC {d['delta_pr_auc']:+.4f} "
            f"({prev_pr:.4f} -> {best['cv_pr_auc_mean']:.4f})"
        )
    oof_saved = args.oof_out or (
        DEFAULT_OOF_FULL_PATH if args.full else (DEFAULT_OOF_BUREAU_PATH if args.bureau else DEFAULT_OOF_PATH)
    )
    meta_saved = args.meta_out or (
        DEFAULT_FULL_META_PATH if args.full else (DEFAULT_BUREAU_META_PATH if args.bureau else DEFAULT_META_PATH)
    )
    print(f"Saved artifacts : {args.folds_out}, {oof_saved}, {meta_saved}, and MLflow ({args.mlruns_dir})")
    print(f"Total runtime   : {summary['runtime_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
