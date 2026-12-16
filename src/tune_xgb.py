"""Resumable Optuna hyperparameter tuning and honest 5-fold re-fit for XGBoost (Day 8).

Reads only data/features_train.parquet, models/cv_folds.npy, models/categories.json,
and models/xgb_summary.json. Held-out test parquets are never opened or referenced,
and no existing Day 7 artifacts in models/ are modified.

Usage:
    python -m src.tune_xgb [--n-trials 40] [--timeout-hours 3.0]
    python -m src.tune_xgb --final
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
import optuna
import pandas as pd
from optuna.importance import get_param_importances
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from src.features import DROP_COLS, _get_peak_rss_mb
from src.xgb_cv import (
    DEFAULT_CATEGORIES_OUT_PATH,
    DEFAULT_FEATURES_TRAIN_PATH,
    DEFAULT_FOLDS_PATH,
    DEFAULT_MLRUNS_DIR,
    DEFAULT_XGB_PARAMS,
    DEFAULT_XGB_SUMMARY_PATH,
    INNER_ES_FRACTION,
    LEAKAGE_AUC_THRESHOLD,
    SEED,
    apply_categories,
    detect_categorical_columns,
    evaluate_xgb_cv,
    fit_categories,
    fit_predict_xgb_fold,
    load_categories,
    load_train_X_y,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TUNING_FOLDS: tuple[int, ...] = (0, 1, 2)
HOLDOUT_FOLDS: tuple[int, ...] = (3, 4)
ALL_FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)

FAST_LR = 0.1
FAST_N_ESTIMATORS = 2000
FAST_EARLY_STOPPING_ROUNDS = 50

FINAL_LR = 0.02
FINAL_N_ESTIMATORS = 3000
FINAL_EARLY_STOPPING_ROUNDS = 100

MIN_REASONABLE_BEST_ITER = 100

MLFLOW_EXPERIMENT_NAME = "lendsense-day8-optuna"
STUDY_NAME = "lendsense_day8_xgb"

DEFAULT_OPTUNA_DB_PATH = PROJECT_ROOT / "models" / "optuna_day8.db"
DEFAULT_OPTUNA_TRIALS_CSV = PROJECT_ROOT / "models" / "optuna_trials.csv"
DEFAULT_BEST_PARAMS_PATH = PROJECT_ROOT / "models" / "best_params.json"
DEFAULT_OOF_TUNED_PATH = PROJECT_ROOT / "models" / "oof_xgb_tuned.npy"
DEFAULT_TUNED_SUMMARY_PATH = PROJECT_ROOT / "models" / "xgb_tuned_summary.json"
DEFAULT_OPTUNA_HISTORY_PLOT = PROJECT_ROOT / "reports" / "optuna_history.png"
DEFAULT_OPTUNA_IMPORTANCE_PLOT = PROJECT_ROOT / "reports" / "optuna_importance.png"

SEARCH_SPACE_BOUNDS: dict[str, tuple[float, float]] = {
    "max_depth": (3, 8),
    "min_child_weight": (5.0, 100.0),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.3, 1.0),
    "reg_lambda": (0.1, 50.0),
}

DAY7_SEARCH_SPACE_PARAMS: dict[str, int | float] = {
    "max_depth": 5,
    "min_child_weight": 30.0,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
}


def sample_xgb_params(trial: optuna.Trial) -> dict[str, int | float]:
    """Sample the five Day 8 XGBoost regularization/structure hyperparameters."""
    return {
        "max_depth": int(trial.suggest_int("max_depth", 3, 8)),
        "min_child_weight": float(trial.suggest_float("min_child_weight", 5.0, 100.0, log=True)),
        "subsample": float(trial.suggest_float("subsample", 0.6, 1.0)),
        "colsample_bytree": float(trial.suggest_float("colsample_bytree", 0.3, 1.0)),
        "reg_lambda": float(trial.suggest_float("reg_lambda", 0.1, 50.0, log=True)),
    }


def _sqlite_storage_url(db_path: Path) -> str:
    """Build a platform-safe SQLAlchemy sqlite:/// URL (relative to CWD when under it)."""
    resolved = db_path.resolve()
    try:
        rel = resolved.relative_to(Path.cwd().resolve())
        return f"sqlite:///{rel.as_posix()}"
    except ValueError:
        return f"sqlite:///{resolved.as_posix()}"


def _log_trial_to_mlflow(
    trial_number: int,
    sampled_params: dict[str, int | float],
    *,
    trial_state: str,
    is_baseline: bool,
    fold_rocs: list[float],
    fold_prs: list[float],
    fold_best_iters: list[int],
    fold_fit_secs: list[float],
    tuning_folds: tuple[int, ...],
    duration_seconds: float,
    objective_value: float | None,
    fast_lr: float,
    fast_n_estimators: int,
    fast_early_stopping: int,
    mlruns_dir: Path,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
) -> str:
    """Log one Optuna trial (COMPLETE or PRUNED) to MLflow."""
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment(experiment_name)

    tag_label = "day7_baseline" if is_baseline else "optuna"
    run_name = f"trial_{trial_number:03d}_{tag_label}"

    params_payload: dict[str, object] = {
        "trial_number": int(trial_number),
        "trial_state": trial_state,
        "is_day7_baseline": bool(is_baseline),
        "learning_rate": float(fast_lr),
        "n_estimators": int(fast_n_estimators),
        "early_stopping_rounds": int(fast_early_stopping),
        "tree_method": str(DEFAULT_XGB_PARAMS["tree_method"]),
        "enable_categorical": bool(DEFAULT_XGB_PARAMS["enable_categorical"]),
        "scale_pos_weight": int(DEFAULT_XGB_PARAMS["scale_pos_weight"]),
        "eval_metric": str(DEFAULT_XGB_PARAMS["eval_metric"]),
        "random_state": SEED,
        "tuning_folds": ",".join(str(f) for f in tuning_folds),
        "best_iterations": json.dumps(fold_best_iters),
        **sampled_params,
    }
    metrics_payload: dict[str, float] = {
        "duration_seconds": float(duration_seconds),
        "n_folds_evaluated": float(len(fold_rocs)),
    }
    for idx, fid in enumerate(tuning_folds[: len(fold_rocs)]):
        metrics_payload[f"fold_{fid}_roc_auc"] = float(fold_rocs[idx])
        metrics_payload[f"fold_{fid}_pr_auc"] = float(fold_prs[idx])
        metrics_payload[f"fold_{fid}_best_iteration"] = float(fold_best_iters[idx])
        metrics_payload[f"fold_{fid}_fit_seconds"] = float(fold_fit_secs[idx])

    if objective_value is not None:
        metrics_payload["objective_roc_auc_folds_0_2"] = float(objective_value)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("trial_state", trial_state)
        mlflow.set_tag("phase", "tuning")
        mlflow.log_params(params_payload)
        mlflow.log_metrics(metrics_payload)
        return str(run.info.run_id)


def make_objective(
    X: pd.DataFrame,
    y: np.ndarray | pd.Series,
    fold_ids: np.ndarray,
    *,
    tuning_folds: tuple[int, ...] = TUNING_FOLDS,
    fast_lr: float = FAST_LR,
    fast_n_estimators: int = FAST_N_ESTIMATORS,
    fast_early_stopping: int = FAST_EARLY_STOPPING_ROUNDS,
    inner_es_fraction: float = INNER_ES_FRACTION,
    seed: int = SEED,
    leakage_auc_threshold: float | None = LEAKAGE_AUC_THRESHOLD,
    mlruns_dir: Path | None = DEFAULT_MLRUNS_DIR,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
):
    """Build an Optuna objective evaluating only outer validation folds 0, 1, 2."""
    for fid in tuning_folds:
        if fid in HOLDOUT_FOLDS:
            raise ValueError(f"Holdout tuning fold {fid} must not enter tuning_folds={tuning_folds}")

    leaked = [col for col in DROP_COLS if col in X.columns]
    if leaked or "TARGET" in X.columns:
        raise AssertionError(f"Forbidden columns present in X: {leaked}")

    y_arr = np.asarray(y, dtype=np.int64)
    fold_arr = np.asarray(fold_ids)

    def objective(trial: optuna.Trial) -> float:
        t_trial_start = time.perf_counter()
        sampled = sample_xgb_params(trial)
        is_baseline = bool(trial.user_attrs.get("is_day7_baseline", False)) or (
            sampled == DAY7_SEARCH_SPACE_PARAMS
        )
        trial.set_user_attr("is_day7_baseline", is_baseline)

        params = dict(DEFAULT_XGB_PARAMS)
        params.update({
            "learning_rate": float(fast_lr),
            "n_estimators": int(fast_n_estimators),
            "early_stopping_rounds": int(fast_early_stopping),
            "random_state": seed,
            **sampled,
        })

        fold_rocs: list[float] = []
        fold_prs: list[float] = []
        fold_best_iters: list[int] = []
        fold_fit_secs: list[float] = []
        trial_state = "COMPLETE"
        objective_val: float | None = None

        try:
            for step_idx, fold_idx in enumerate(tuning_folds):
                if fold_idx in HOLDOUT_FOLDS:
                    raise AssertionError(f"Fold {fold_idx} is locked from tuning!")

                fold_res = fit_predict_xgb_fold(
                    X,
                    y_arr,
                    fold_arr,
                    fold_idx,
                    params,
                    inner_es_fraction=inner_es_fraction,
                    seed=seed,
                    verbose_eval=False,
                    extract_importance=False,
                )
                fm = fold_res["metrics"]  # type: ignore[assignment]
                del fold_res

                roc_val = float(fm["roc_auc"])
                fold_rocs.append(roc_val)
                fold_prs.append(float(fm["pr_auc"]))
                fold_best_iters.append(int(fm["best_iteration"]))
                fold_fit_secs.append(float(fm["fit_seconds"]))

                running_mean = float(np.mean(fold_rocs))
                trial.report(running_mean, step=step_idx)

                if leakage_auc_threshold is not None and running_mean > leakage_auc_threshold:
                    raise RuntimeError(
                        f"Trial {trial.number} running ROC-AUC {running_mean:.4f} > {leakage_auc_threshold:.2f}; "
                        "stop and investigate leakage!"
                    )

                if step_idx < len(tuning_folds) - 1 and trial.should_prune():
                    trial_state = "PRUNED"
                    raise optuna.TrialPruned(
                        f"Pruned at fold {fold_idx} (step={step_idx}) with running ROC-AUC={running_mean:.4f}"
                    )

            objective_val = float(np.mean(fold_rocs))
            return objective_val
        except optuna.TrialPruned:
            trial_state = "PRUNED"
            raise
        except Exception:
            trial_state = "FAIL"
            raise
        finally:
            duration_s = float(time.perf_counter() - t_trial_start)
            trial.set_user_attr("fold_rocs", [round(v, 6) for v in fold_rocs])
            trial.set_user_attr("fold_prs", [round(v, 6) for v in fold_prs])
            trial.set_user_attr("best_iterations", fold_best_iters)
            trial.set_user_attr("fold_fit_seconds", fold_fit_secs)
            trial.set_user_attr("duration_seconds", round(duration_s, 2))

            if mlruns_dir is not None and trial_state in ("COMPLETE", "PRUNED"):
                _log_trial_to_mlflow(
                    trial.number,
                    sampled,
                    trial_state=trial_state,
                    is_baseline=is_baseline,
                    fold_rocs=fold_rocs,
                    fold_prs=fold_prs,
                    fold_best_iters=fold_best_iters,
                    fold_fit_secs=fold_fit_secs,
                    tuning_folds=tuning_folds,
                    duration_seconds=duration_s,
                    objective_value=objective_val,
                    fast_lr=fast_lr,
                    fast_n_estimators=fast_n_estimators,
                    fast_early_stopping=fast_early_stopping,
                    mlruns_dir=mlruns_dir,
                    experiment_name=experiment_name,
                )

            obj_str = f"{objective_val:.4f}" if objective_val is not None else "PRUNED/FAIL"
            print(
                f"[Trial {trial.number:02d} | {trial_state:8s}] obj={obj_str} | "
                f"rocs={[round(v, 4) for v in fold_rocs]} | iters={fold_best_iters} | "
                f"params={{depth={sampled['max_depth']}, mcw={sampled['min_child_weight']:.1f}, "
                f"sub={sampled['subsample']:.2f}, col={sampled['colsample_bytree']:.2f}, "
                f"lam={sampled['reg_lambda']:.2f}}} | {duration_s:.1f}s",
                flush=True,
            )
            gc.collect()

    return objective


def trials_to_dataframe(study: optuna.Study) -> pd.DataFrame:
    """Convert Optuna study trials into a clean tabular summary DataFrame."""
    rows: list[dict[str, object]] = []
    for t in study.trials:
        if t.state == TrialState.WAITING:
            continue
        duration_s = t.user_attrs.get("duration_seconds")
        if duration_s is None and t.duration is not None:
            duration_s = round(float(t.duration.total_seconds()), 2)

        fold_rocs = t.user_attrs.get("fold_rocs", [])
        rows.append({
            "trial_number": int(t.number),
            "max_depth": t.params.get("max_depth"),
            "min_child_weight": t.params.get("min_child_weight"),
            "subsample": t.params.get("subsample"),
            "colsample_bytree": t.params.get("colsample_bytree"),
            "reg_lambda": t.params.get("reg_lambda"),
            "objective": float(t.value) if t.value is not None else np.nan,
            "state": t.state.name,
            "duration_seconds": float(duration_s) if duration_s is not None else np.nan,
            "is_day7_baseline": bool(t.user_attrs.get("is_day7_baseline", False)),
            "fold_0_roc_auc": float(fold_rocs[0]) if len(fold_rocs) > 0 else np.nan,
            "fold_1_roc_auc": float(fold_rocs[1]) if len(fold_rocs) > 1 else np.nan,
            "fold_2_roc_auc": float(fold_rocs[2]) if len(fold_rocs) > 2 else np.nan,
            "best_iterations": json.dumps(t.user_attrs.get("best_iterations", [])),
        })
    return pd.DataFrame(rows)


def write_trials_csv(study: optuna.Study, out_path: Path = DEFAULT_OPTUNA_TRIALS_CSV) -> Path:
    """Persist current Optuna trials table to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = trials_to_dataframe(study)
    df.to_csv(out_path, index=False)
    return out_path


def save_best_params(payload: dict[str, object], path: Path = DEFAULT_BEST_PARAMS_PATH) -> Path:
    """Write best Optuna hyperparameters and comparison summary to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def load_best_params(path: Path = DEFAULT_BEST_PARAMS_PATH) -> dict[str, object]:
    """Read best Optuna hyperparameters and comparison summary from JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compute_study_param_importances(study: optuna.Study) -> dict[str, float]:
    """Compute Optuna fANOVA parameter importances safely over completed trials."""
    complete_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if len(complete_trials) < 2:
        return {}
    try:
        imp = get_param_importances(study)
        return {str(k): float(v) for k, v in imp.items()}
    except Exception:
        return {}


def plot_optuna_history(
    study: optuna.Study,
    out_path: Path = DEFAULT_OPTUNA_HISTORY_PLOT,
    *,
    day7_baseline_score: float | None = None,
) -> Path:
    """Plot Optuna optimization history and best-so-far ROC-AUC curve."""
    complete_trials = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
    pruned_trials = [t for t in study.trials if t.state == TrialState.PRUNED]

    fig, ax = plt.subplots(figsize=(10.0, 5.8), facecolor="white")
    ax.set_facecolor("white")

    if complete_trials:
        x_comp = [t.number for t in complete_trials]
        y_comp = [float(t.value) for t in complete_trials]  # type: ignore[arg-type]
        best_so_far = np.maximum.accumulate(y_comp)

        ax.scatter(x_comp, y_comp, color="#4c78a8", alpha=0.8, s=42, zorder=3, label="Completed Trials")
        ax.step(x_comp, best_so_far, where="post", color="#1b4f72", linewidth=2.0, zorder=4, label="Best So Far")

        best_idx = int(np.argmax(y_comp))
        ax.scatter(
            [x_comp[best_idx]],
            [y_comp[best_idx]],
            color="#d62728",
            s=95,
            zorder=5,
            marker="*",
            label=f"Best Trial #{x_comp[best_idx]} ({y_comp[best_idx]:.4f})",
        )

    if pruned_trials:
        px = []
        py = []
        for t in pruned_trials:
            if t.intermediate_values:
                last_step = max(t.intermediate_values.keys())
                px.append(t.number)
                py.append(float(t.intermediate_values[last_step]))
        if px:
            ax.scatter(px, py, color="#e67e22", marker="x", s=40, alpha=0.75, zorder=2, label="Pruned (Last Intermediate)")

    if day7_baseline_score is not None:
        ax.axhline(
            day7_baseline_score,
            color="#2e7d32",
            linestyle="--",
            linewidth=1.3,
            label=f"Enqueued Day 7 Params @ lr=0.1 ({day7_baseline_score:.4f})",
        )

    ax.set_title("Optuna XGBoost Tuning History (Folds 0–2, lr=0.1)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Trial Number", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean Outer CV ROC-AUC (Folds 0–2)", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_optuna_importance(
    importances: dict[str, float],
    out_path: Path = DEFAULT_OPTUNA_IMPORTANCE_PLOT,
) -> Path:
    """Plot horizontal bar chart of Optuna hyperparameter importances."""
    fig, ax = plt.subplots(figsize=(8.8, 4.8), facecolor="white")
    ax.set_facecolor("white")

    if importances:
        sorted_items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
        names = [k for k, _ in sorted_items][::-1]
        vals_pct = [float(v) * 100.0 for _, v in sorted_items][::-1]

        bars = ax.barh(range(len(names)), vals_pct, color="#2b5c8f", height=0.62)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=10)
        max_v = max(vals_pct) if vals_pct else 1.0
        ax.set_xlim(0.0, max(max_v * 1.18, 5.0))
        for bar, val in zip(bars, vals_pct):
            ax.text(
                val + max_v * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=9,
                color="#222222",
            )
    else:
        ax.text(0.5, 0.5, "Insufficient completed trials for importance estimation", ha="center", va="center")
        ax.set_yticks([])

    ax.set_xlabel("Hyperparameter Importance (%, fANOVA)", fontsize=10, fontweight="bold")
    ax.set_title("Optuna Hyperparameter Importances (Folds 0–2 Objective)", fontsize=12, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _load_prepared_train_data(
    features_train_path: Path,
    folds_path: Path,
    categories_path: Path | None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str], list[str]]:
    """Load training X (float32 + saved category vocab), y, and Day 4 fold_ids."""
    if not folds_path.exists():
        raise FileNotFoundError(f"Expected Day 4 CV folds at {folds_path}")

    X, y, num_cols, cat_cols = load_train_X_y(features_train_path)
    fold_ids = np.load(folds_path)
    if len(fold_ids) != len(y):
        raise AssertionError(f"Fold array length {len(fold_ids)} != train rows {len(y)}")

    if categories_path is not None and categories_path.exists():
        categories_map = load_categories(categories_path)
        expected_cats = detect_categorical_columns(X)
        if set(categories_map.keys()) != set(expected_cats):
            raise AssertionError(
                f"Saved categories keys {sorted(categories_map)} != detected {sorted(expected_cats)}"
            )
    else:
        categories_map = fit_categories(X, cat_cols=cat_cols)

    X = apply_categories(X, categories_map, inplace=True)
    gc.collect()
    return X, y, fold_ids, num_cols, cat_cols


def run_tuning_study(
    *,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    folds_path: Path = DEFAULT_FOLDS_PATH,
    categories_path: Path | None = DEFAULT_CATEGORIES_OUT_PATH,
    db_path: Path = DEFAULT_OPTUNA_DB_PATH,
    trials_csv: Path = DEFAULT_OPTUNA_TRIALS_CSV,
    best_params_out: Path = DEFAULT_BEST_PARAMS_PATH,
    history_plot_out: Path = DEFAULT_OPTUNA_HISTORY_PLOT,
    importance_plot_out: Path = DEFAULT_OPTUNA_IMPORTANCE_PLOT,
    mlruns_dir: Path | None = DEFAULT_MLRUNS_DIR,
    study_name: str = STUDY_NAME,
    n_trials: int = 40,
    timeout_hours: float = 3.0,
    n_startup_trials: int = 8,
    fast_lr: float = FAST_LR,
    fast_n_estimators: int = FAST_N_ESTIMATORS,
    fast_early_stopping: int = FAST_EARLY_STOPPING_ROUNDS,
    leakage_auc_threshold: float | None = LEAKAGE_AUC_THRESHOLD,
    seed: int = SEED,
    X_y_folds: tuple[pd.DataFrame, np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """Run or resume sequential Optuna tuning on folds 0-2 using sqlite storage."""
    t_start = time.perf_counter()

    if X_y_folds is not None:
        X, y, fold_ids = X_y_folds
        cat_cols = detect_categorical_columns(X)
        num_cols = [c for c in X.columns if c not in set(cat_cols)]
    else:
        X, y, fold_ids, num_cols, cat_cols = _load_prepared_train_data(
            features_train_path,
            folds_path,
            categories_path,
        )

    leaked = [col for col in DROP_COLS if col in X.columns]
    if leaked or "TARGET" in X.columns:
        raise AssertionError(f"DROP_COLS/TARGET leaked into model matrix: {leaked}")

    x_mem_mb = round(float(X.memory_usage(deep=True).sum()) / (1024.0 ** 2), 2)
    print("=== Day 8 Optuna Tuning Pre-Checks ===", flush=True)
    print(f"Train rows            : {len(X):,}", flush=True)
    print(f"Model matrix features : {X.shape[1]} ({len(num_cols)} numeric float32, {len(cat_cols)} categorical)", flush=True)
    print(f"DROP_COLS & TARGET    : verified absent (True)", flush=True)
    print(f"X memory footprint    : {x_mem_mb:.2f} MB", flush=True)
    print(f"Tuning folds          : {TUNING_FOLDS} (folds {HOLDOUT_FOLDS} untouched)", flush=True)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    storage_url = _sqlite_storage_url(db_path)

    sampler = TPESampler(seed=seed)
    pruner = MedianPruner(n_startup_trials=n_startup_trials, n_warmup_steps=0)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    active_or_done = (
        TrialState.COMPLETE,
        TrialState.PRUNED,
        TrialState.WAITING,
        TrialState.RUNNING,
    )
    has_baseline = any(
        t.state in active_or_done
        and (bool(t.user_attrs.get("is_day7_baseline")) or t.params == DAY7_SEARCH_SPACE_PARAMS)
        for t in study.trials
    )
    if not has_baseline:
        study.enqueue_trial(DAY7_SEARCH_SPACE_PARAMS, user_attrs={"is_day7_baseline": True})

    finished_states = (TrialState.COMPLETE, TrialState.PRUNED)
    finished_before = sum(1 for t in study.trials if t.state in finished_states)
    remaining_trials = max(0, int(n_trials) - finished_before)
    timeout_seconds = max(0.0, float(timeout_hours) * 3600.0) if timeout_hours is not None else None

    print(
        f"Optuna study '{study_name}' @ {storage_url} | finished={finished_before} | "
        f"target_total={n_trials} | remaining={remaining_trials} | timeout_hours={timeout_hours}",
        flush=True,
    )

    if remaining_trials > 0:
        objective = make_objective(
            X,
            y,
            fold_ids,
            tuning_folds=TUNING_FOLDS,
            fast_lr=fast_lr,
            fast_n_estimators=fast_n_estimators,
            fast_early_stopping=fast_early_stopping,
            inner_es_fraction=INNER_ES_FRACTION,
            seed=seed,
            leakage_auc_threshold=leakage_auc_threshold,
            mlruns_dir=mlruns_dir,
            experiment_name=MLFLOW_EXPERIMENT_NAME,
        )

        def _csv_callback(st: optuna.Study, _trial: optuna.trial.FrozenTrial) -> None:
            write_trials_csv(st, trials_csv)

        study.optimize(
            objective,
            n_trials=remaining_trials,
            timeout=timeout_seconds,
            n_jobs=1,
            callbacks=[_csv_callback],
            gc_after_trial=True,
        )

    if X_y_folds is None:
        del X, y
        gc.collect()

    write_trials_csv(study, trials_csv)

    complete_trials = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
    pruned_trials = [t for t in study.trials if t.state == TrialState.PRUNED]
    failed_trials = [t for t in study.trials if t.state == TrialState.FAIL]
    if not complete_trials:
        raise RuntimeError("Optuna study finished with zero completed trials.")

    best_trial = study.best_trial
    day7_candidates = [
        t for t in complete_trials
        if bool(t.user_attrs.get("is_day7_baseline")) or t.params == DAY7_SEARCH_SPACE_PARAMS
    ]
    day7_trial = day7_candidates[0] if day7_candidates else None
    day7_score = float(day7_trial.value) if day7_trial is not None and day7_trial.value is not None else None

    param_importances = compute_study_param_importances(study)
    plot_optuna_history(study, history_plot_out, day7_baseline_score=day7_score)
    plot_optuna_importance(param_importances, importance_plot_out)

    best_score = float(best_trial.value)  # type: ignore[arg-type]
    delta_vs_day7 = (best_score - day7_score) if day7_score is not None else None

    best_payload: dict[str, object] = {
        "study_name": study_name,
        "storage_url": storage_url,
        "best_trial_number": int(best_trial.number),
        "best_value_folds_0_2": best_score,
        "best_params": {
            "max_depth": int(best_trial.params["max_depth"]),
            "min_child_weight": float(best_trial.params["min_child_weight"]),
            "subsample": float(best_trial.params["subsample"]),
            "colsample_bytree": float(best_trial.params["colsample_bytree"]),
            "reg_lambda": float(best_trial.params["reg_lambda"]),
        },
        "day7_baseline_trial_number": int(day7_trial.number) if day7_trial is not None else None,
        "day7_baseline_params": dict(DAY7_SEARCH_SPACE_PARAMS),
        "day7_baseline_value_folds_0_2": day7_score,
        "fast_protocol_delta_vs_day7": delta_vs_day7,
        "fast_protocol_config": {
            "learning_rate": float(fast_lr),
            "n_estimators": int(fast_n_estimators),
            "early_stopping_rounds": int(fast_early_stopping),
            "tuning_folds": list(TUNING_FOLDS),
            "inner_es_fraction": INNER_ES_FRACTION,
            "seed": seed,
            "n_startup_trials": int(n_startup_trials),
            "n_warmup_steps": 0,
        },
        "param_importances": param_importances,
        "study_summary": {
            "n_trials_total": len(study.trials),
            "n_complete": len(complete_trials),
            "n_pruned": len(pruned_trials),
            "n_fail": len(failed_trials),
        },
        "tuning_runtime_seconds": round(float(time.perf_counter() - t_start), 2),
        "peak_rss_mb": round(_get_peak_rss_mb(), 1) if _get_peak_rss_mb() is not None else None,
    }
    save_best_params(best_payload, best_params_out)
    return best_payload


def compute_day7_paired_comparison(
    tuned_fold_metrics: list[dict[str, object]],
    day7_summary_path: Path = DEFAULT_XGB_SUMMARY_PATH,
) -> dict[str, object]:
    """Compare Day 8 tuned 5-fold CV against Day 7 baseline on all folds, 0-2, and 3-4."""
    with open(day7_summary_path, encoding="utf-8") as f:
        d7 = json.load(f)

    d7_by_fold = {int(fm["fold"]): fm for fm in d7["fold_metrics"]}
    per_fold: list[dict[str, object]] = []
    for fm in tuned_fold_metrics:
        fid = int(fm["fold"])
        if fid not in d7_by_fold:
            raise KeyError(f"Fold {fid} missing from {day7_summary_path}")
        d7_roc = float(d7_by_fold[fid]["roc_auc"])
        d7_pr = float(d7_by_fold[fid]["pr_auc"])
        t_roc = float(fm["roc_auc"])
        t_pr = float(fm["pr_auc"])
        per_fold.append({
            "fold": fid,
            "split_role": "tuning_optimistic" if fid in TUNING_FOLDS else "untouched_honest",
            "tuned_roc_auc": t_roc,
            "day7_roc_auc": d7_roc,
            "roc_auc_delta": t_roc - d7_roc,
            "tuned_pr_auc": t_pr,
            "day7_pr_auc": d7_pr,
            "pr_auc_delta": t_pr - d7_pr,
            "tuned_best_iteration": int(fm["best_iteration"]),
            "day7_best_iteration": int(d7_by_fold[fid]["best_iteration"]),
        })

    def _subset_stats(fold_subset: tuple[int, ...]) -> dict[str, float]:
        rows = [r for r in per_fold if int(r["fold"]) in fold_subset]
        return {
            "day7_roc_auc_mean": float(np.mean([float(r["day7_roc_auc"]) for r in rows])),
            "tuned_roc_auc_mean": float(np.mean([float(r["tuned_roc_auc"]) for r in rows])),
            "mean_roc_auc_delta": float(np.mean([float(r["roc_auc_delta"]) for r in rows])),
            "day7_pr_auc_mean": float(np.mean([float(r["day7_pr_auc"]) for r in rows])),
            "tuned_pr_auc_mean": float(np.mean([float(r["tuned_pr_auc"]) for r in rows])),
            "mean_pr_auc_delta": float(np.mean([float(r["pr_auc_delta"]) for r in rows])),
        }

    all_stats = _subset_stats(ALL_FOLDS)
    folds_0_2 = _subset_stats(TUNING_FOLDS)
    folds_3_4 = _subset_stats(HOLDOUT_FOLDS)

    honest_delta = folds_3_4["mean_roc_auc_delta"]
    if honest_delta > 0.0:
        recommendation = (
            f"Use tuned parameters: honest untouched folds 3-4 gained {honest_delta:+.4f} ROC-AUC "
            f"(PR-AUC {folds_3_4['mean_pr_auc_delta']:+.4f}); trust folds 3-4 over optimistic folds 0-2 "
            f"({folds_0_2['mean_roc_auc_delta']:+.4f})."
        )
    else:
        recommendation = (
            f"Keep Day 7 parameters: tuned model did NOT improve untouched folds 3-4 "
            f"(ROC-AUC delta {honest_delta:+.4f}, PR-AUC {folds_3_4['mean_pr_auc_delta']:+.4f}); "
            f"do not trust the optimistic folds 0-2 tuning delta ({folds_0_2['mean_roc_auc_delta']:+.4f})."
        )

    return {
        "day7_cv_roc_auc_mean": float(d7["cv_roc_auc_mean"]),
        "day7_cv_roc_auc_std": float(d7["cv_roc_auc_std"]),
        "day7_cv_pr_auc_mean": float(d7["cv_pr_auc_mean"]),
        "day7_cv_pr_auc_std": float(d7["cv_pr_auc_std"]),
        "per_fold": per_fold,
        "all_folds": all_stats,
        "folds_0_2_optimistic": folds_0_2,
        "folds_3_4_honest": folds_3_4,
        "honest_gain_positive": bool(honest_delta > 0.0),
        "recommendation": recommendation,
    }


def _log_final_refit_to_mlflow(
    cv_results: dict[str, object],
    sanity: dict[str, object],
    day7_cmp: dict[str, object] | None,
    best_payload: dict[str, object],
    mlruns_dir: Path,
    total_runtime_seconds: float,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
) -> str:
    """Log the final lr=0.02 5-fold refit to MLflow under run name 'final_refit_lr0.02'."""
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment(experiment_name)

    params = dict(cv_results["xgb_params"])  # type: ignore[arg-type]
    log_params_dict: dict[str, object] = {
        "model": "XGBClassifier",
        "source_trial": best_payload.get("best_trial_number"),
        "n_splits": len(cv_results["fold_metrics"]),  # type: ignore[arg-type]
        "inner_es_fraction": INNER_ES_FRACTION,
        "seed": SEED,
        "n_rows": int(sanity["n_rows"]),
        "n_raw_features": int(sanity["n_raw_features"]),
        "n_num_features": int(sanity["n_num_features"]),
        "n_cat_features": int(sanity["n_cat_features"]),
        "best_iterations": json.dumps(cv_results["best_iterations"]),
        **params,
    }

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
        "total_runtime_seconds": float(total_runtime_seconds),
    }

    for fm in cv_results["fold_metrics"]:  # type: ignore[attr-defined]
        fid = int(fm["fold"])
        metrics_dict[f"fold_{fid}_roc_auc"] = float(fm["roc_auc"])
        metrics_dict[f"fold_{fid}_pr_auc"] = float(fm["pr_auc"])
        metrics_dict[f"fold_{fid}_best_iteration"] = float(fm["best_iteration"])
        metrics_dict[f"fold_{fid}_fit_seconds"] = float(fm["fit_seconds"])

    if day7_cmp is not None:
        metrics_dict["delta_roc_auc_all_folds_vs_day7"] = float(day7_cmp["all_folds"]["mean_roc_auc_delta"])  # type: ignore[index]
        metrics_dict["delta_pr_auc_all_folds_vs_day7"] = float(day7_cmp["all_folds"]["mean_pr_auc_delta"])  # type: ignore[index]
        metrics_dict["delta_roc_auc_folds_0_2_optimistic"] = float(day7_cmp["folds_0_2_optimistic"]["mean_roc_auc_delta"])  # type: ignore[index]
        metrics_dict["delta_roc_auc_folds_3_4_honest"] = float(day7_cmp["folds_3_4_honest"]["mean_roc_auc_delta"])  # type: ignore[index]
        metrics_dict["delta_pr_auc_folds_3_4_honest"] = float(day7_cmp["folds_3_4_honest"]["mean_pr_auc_delta"])  # type: ignore[index]

    with mlflow.start_run(run_name="final_refit_lr0.02") as run:
        mlflow.set_tag("phase", "final_refit")
        mlflow.log_params(log_params_dict)
        mlflow.log_metrics(metrics_dict)
        return str(run.info.run_id)


def run_final_refit(
    *,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    folds_path: Path = DEFAULT_FOLDS_PATH,
    categories_path: Path | None = DEFAULT_CATEGORIES_OUT_PATH,
    best_params_path: Path = DEFAULT_BEST_PARAMS_PATH,
    day7_summary_path: Path = DEFAULT_XGB_SUMMARY_PATH,
    oof_tuned_out: Path = DEFAULT_OOF_TUNED_PATH,
    summary_tuned_out: Path = DEFAULT_TUNED_SUMMARY_PATH,
    mlruns_dir: Path | None = DEFAULT_MLRUNS_DIR,
    final_lr: float = FINAL_LR,
    final_n_estimators: int = FINAL_N_ESTIMATORS,
    final_early_stopping: int = FINAL_EARLY_STOPPING_ROUNDS,
    leakage_auc_threshold: float | None = LEAKAGE_AUC_THRESHOLD,
    seed: int = SEED,
) -> dict[str, object]:
    """Re-fit best Optuna parameters at lr=0.02 across all 5 Day 7 folds for honest comparison."""
    t_start = time.perf_counter()

    best_payload = load_best_params(best_params_path)
    best_5 = best_payload["best_params"]  # type: ignore[assignment]

    final_params = dict(DEFAULT_XGB_PARAMS)
    final_params.update({
        "learning_rate": float(final_lr),
        "n_estimators": int(final_n_estimators),
        "early_stopping_rounds": int(final_early_stopping),
        "random_state": seed,
        **best_5,  # type: ignore[arg-type]
    })

    X, y, fold_ids, num_cols, cat_cols = _load_prepared_train_data(
        features_train_path,
        folds_path,
        categories_path,
    )

    sanity = {
        "n_rows": int(len(X)),
        "n_raw_features": int(X.shape[1]),
        "n_num_features": len(num_cols),
        "n_cat_features": len(cat_cols),
        "drop_cols_verified_absent": all(c not in X.columns for c in DROP_COLS),
        "target_verified_absent": "TARGET" not in X.columns,
        "default_rate": float(y.mean()),
        "x_memory_mb": round(float(X.memory_usage(deep=True).sum()) / (1024.0 ** 2), 2),
    }

    print("=== Day 8 Final Re-Fit (lr=0.02, 5-Fold CV) Pre-Checks ===", flush=True)
    print(f"Train rows            : {sanity['n_rows']:,}", flush=True)
    print(f"Model matrix features : {sanity['n_raw_features']} ({sanity['n_num_features']} numeric float32, {sanity['n_cat_features']} categorical)", flush=True)
    print(f"DROP_COLS & TARGET    : verified absent ({sanity['drop_cols_verified_absent'] and sanity['target_verified_absent']})", flush=True)
    print(f"Best trial params     : {best_5}", flush=True)

    cv_results = evaluate_xgb_cv(
        X,
        y,
        fold_ids,
        xgb_params=final_params,
        inner_es_fraction=INNER_ES_FRACTION,
        seed=seed,
        leakage_auc_threshold=leakage_auc_threshold,
        verbose_eval=False,
    )

    del X, y
    gc.collect()

    oof_tuned_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(oof_tuned_out, cv_results["oof_preds"])

    day7_cmp = (
        compute_day7_paired_comparison(cv_results["fold_metrics"], day7_summary_path)  # type: ignore[arg-type]
        if day7_summary_path.exists()
        else None
    )

    best_iters = [int(b) for b in cv_results["best_iterations"]]  # type: ignore[attr-defined]
    any_iter_below_100 = any(b < MIN_REASONABLE_BEST_ITER for b in best_iters)
    any_iter_capped = any(b >= int(final_n_estimators) - 1 for b in best_iters)
    oof_mean = float(cv_results["mean_oof_pred"])
    default_rate = float(cv_results["default_rate"])

    total_runtime = float(time.perf_counter() - t_start)
    peak_rss_mb = _get_peak_rss_mb()

    mlflow_run_id = (
        _log_final_refit_to_mlflow(
            cv_results,
            sanity,
            day7_cmp,
            best_payload,
            mlruns_dir,
            total_runtime,
        )
        if mlruns_dir is not None
        else None
    )

    summary_payload = {
        "model": "XGBoost (tuned)",
        "source_best_trial": best_payload.get("best_trial_number"),
        "params": cv_results["xgb_params"],
        "seed": seed,
        "n_splits": len(cv_results["fold_metrics"]),  # type: ignore[arg-type]
        "inner_es_fraction": INNER_ES_FRACTION,
        "n_rows": sanity["n_rows"],
        "n_raw_features": sanity["n_raw_features"],
        "n_num_features": sanity["n_num_features"],
        "n_cat_features": sanity["n_cat_features"],
        "x_memory_mb": sanity["x_memory_mb"],
        "pr_auc_baseline": default_rate,
        "mean_oof_pred": oof_mean,
        "mean_oof_abs_diff_vs_default_rate": abs(oof_mean - default_rate),
        "cv_roc_auc_mean": cv_results["cv_roc_auc_mean"],
        "cv_roc_auc_std": cv_results["cv_roc_auc_std"],
        "cv_pr_auc_mean": cv_results["cv_pr_auc_mean"],
        "cv_pr_auc_std": cv_results["cv_pr_auc_std"],
        "oof_roc_auc": cv_results["oof_roc_auc"],
        "oof_pr_auc": cv_results["oof_pr_auc"],
        "best_iterations": best_iters,
        "best_iteration_mean": cv_results["best_iteration_mean"],
        "best_iteration_median": cv_results["best_iteration_median"],
        "best_iteration_std": cv_results["best_iteration_std"],
        "fold_metrics": cv_results["fold_metrics"],
        "paired_comparison_vs_day7": day7_cmp,
        "sanity_checks": {
            "drop_cols_verified_absent": sanity["drop_cols_verified_absent"],
            "target_verified_absent": sanity["target_verified_absent"],
            "cv_roc_auc_threshold": leakage_auc_threshold,
            "cv_roc_auc_above_threshold": bool(
                leakage_auc_threshold is not None and float(cv_results["cv_roc_auc_mean"]) > leakage_auc_threshold
            ),
            "any_best_iteration_below_100": any_iter_below_100,
            "any_best_iteration_capped_at_n_estimators": any_iter_capped,
        },
        "mlflow_experiment": MLFLOW_EXPERIMENT_NAME,
        "mlflow_run_id": mlflow_run_id,
        "runtime_seconds": round(total_runtime, 2),
        "peak_rss_mb": round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
    }
    summary_tuned_out.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_tuned_out, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload


def _print_tuning_summary(best_payload: dict[str, object], args: argparse.Namespace) -> None:
    st = best_payload["study_summary"]  # type: ignore[assignment]
    print("\n=== Day 8 Optuna Tuning Summary (Folds 0–2, lr=0.1) ===", flush=True)
    print(
        f"Trials summary    : total={st['n_trials_total']} | complete={st['n_complete']} | "
        f"pruned={st['n_pruned']} | fail={st['n_fail']}",
        flush=True,
    )
    print(
        f"Best trial        : #{best_payload['best_trial_number']} | "
        f"folds 0-2 ROC-AUC = {best_payload['best_value_folds_0_2']:.4f}",
        flush=True,
    )
    if best_payload["day7_baseline_value_folds_0_2"] is not None:
        print(
            f"Day 7 enqueued    : #{best_payload['day7_baseline_trial_number']} | "
            f"folds 0-2 ROC-AUC = {best_payload['day7_baseline_value_folds_0_2']:.4f} | "
            f"delta = {best_payload['fast_protocol_delta_vs_day7']:+.4f}",
            flush=True,
        )
    print(f"Best parameters   : {best_payload['best_params']}", flush=True)
    imp = best_payload.get("param_importances") or {}
    if imp:
        print("Param importances :", flush=True)
        for rank, (name, val) in enumerate(sorted(imp.items(), key=lambda kv: kv[1], reverse=True), start=1):  # type: ignore[union-attr]
            print(f"  {rank}. {name:18s}: {val:.4f} ({val*100:5.1f}%)", flush=True)
    print(
        f"Saved artifacts   : {args.db_path}, {args.trials_csv}, {args.best_params_out}, "
        f"{args.history_plot}, {args.importance_plot}, MLflow ({args.mlruns_dir})",
        flush=True,
    )
    print(
        f"Tuning runtime    : {best_payload['tuning_runtime_seconds']:.1f}s | Peak RSS: {best_payload['peak_rss_mb']} MB",
        flush=True,
    )


def _print_final_summary(summary: dict[str, object], args: argparse.Namespace) -> None:
    print("\n=== Day 8 Final Re-Fit Summary (lr=0.02, 5-Fold CV) ===", flush=True)
    print(f"Mean CV ROC-AUC : {summary['cv_roc_auc_mean']:.4f} +/- {summary['cv_roc_auc_std']:.4f}", flush=True)
    print(f"Mean CV PR-AUC  : {summary['cv_pr_auc_mean']:.4f} +/- {summary['cv_pr_auc_std']:.4f}", flush=True)
    print(f"Overall OOF     : ROC-AUC = {summary['oof_roc_auc']:.4f} | PR-AUC = {summary['oof_pr_auc']:.4f}", flush=True)
    print(
        f"Mean OOF pred   : {summary['mean_oof_pred']:.6f} (train default rate = {summary['pr_auc_baseline']:.6f}, "
        f"abs diff = {summary['mean_oof_abs_diff_vs_default_rate']:.6f})",
        flush=True,
    )
    print(
        f"best_iteration  : {summary['best_iterations']} | mean = {summary['best_iteration_mean']:.1f} | "
        f"median = {summary['best_iteration_median']:.1f}",
        flush=True,
    )
    sc = summary["sanity_checks"]  # type: ignore[assignment]
    print(
        f"Sanity checks   : drop_cols_absent={sc['drop_cols_verified_absent']} | "
        f"iter<100={sc['any_best_iteration_below_100']} | iter_capped={sc['any_best_iteration_capped_at_n_estimators']}",
        flush=True,
    )

    cmp_d7 = summary.get("paired_comparison_vs_day7")
    if cmp_d7:
        print("\n=== Paired Comparison vs Day 7 XGBoost (All 5 Folds) ===", flush=True)
        for row in cmp_d7["per_fold"]:  # type: ignore[index]
            print(
                f"  Fold {row['fold']} ({row['split_role']:17s}): "
                f"Tuned={row['tuned_roc_auc']:.4f} vs Day7={row['day7_roc_auc']:.4f} "
                f"(delta={row['roc_auc_delta']:+.4f}) | PR delta={row['pr_auc_delta']:+.4f} | "
                f"iter {row['tuned_best_iteration']} vs {row['day7_best_iteration']}",
                flush=True,
            )
        f02 = cmp_d7["folds_0_2_optimistic"]  # type: ignore[index]
        f34 = cmp_d7["folds_3_4_honest"]  # type: ignore[index]
        fall = cmp_d7["all_folds"]  # type: ignore[index]
        print(
            f"Folds 0-2 (OPTIMISTIC - used for tuning)  : ROC delta = {f02['mean_roc_auc_delta']:+.4f} "
            f"({f02['day7_roc_auc_mean']:.4f} -> {f02['tuned_roc_auc_mean']:.4f}) | PR delta = {f02['mean_pr_auc_delta']:+.4f}",
            flush=True,
        )
        print(
            f"Folds 3-4 (HONEST - untouched check folds) : ROC delta = {f34['mean_roc_auc_delta']:+.4f} "
            f"({f34['day7_roc_auc_mean']:.4f} -> {f34['tuned_roc_auc_mean']:.4f}) | PR delta = {f34['mean_pr_auc_delta']:+.4f}",
            flush=True,
        )
        print(
            f"All 5 folds overall                        : ROC delta = {fall['mean_roc_auc_delta']:+.4f} "
            f"({fall['day7_roc_auc_mean']:.4f} -> {fall['tuned_roc_auc_mean']:.4f}) | PR delta = {fall['mean_pr_auc_delta']:+.4f}",
            flush=True,
        )
        print(f"HONEST VERDICT (trust folds 3-4): {cmp_d7['recommendation']}", flush=True)  # type: ignore[index]

    print(
        f"Saved artifacts : {args.oof_tuned_out}, {args.summary_tuned_out}, MLflow ({args.mlruns_dir})",
        flush=True,
    )
    print(f"Total runtime   : {summary['runtime_seconds']:.1f}s | Peak RSS: {summary['peak_rss_mb']} MB", flush=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 8 Optuna tuning and final 5-fold re-fit for XGBoost.")
    parser.add_argument("--n-trials", type=int, default=40, help="Target total Optuna trials (default: 40).")
    parser.add_argument("--timeout-hours", type=float, default=3.0, help="Optuna time budget in hours (default: 3.0).")
    parser.add_argument("--final", action="store_true", help="Run final 5-fold lr=0.02 refit from models/best_params.json.")
    parser.add_argument("--features-train-path", type=Path, default=DEFAULT_FEATURES_TRAIN_PATH)
    parser.add_argument("--folds-path", type=Path, default=DEFAULT_FOLDS_PATH)
    parser.add_argument("--categories-path", type=Path, default=DEFAULT_CATEGORIES_OUT_PATH)
    parser.add_argument("--day7-summary-path", type=Path, default=DEFAULT_XGB_SUMMARY_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_OPTUNA_DB_PATH)
    parser.add_argument("--trials-csv", type=Path, default=DEFAULT_OPTUNA_TRIALS_CSV)
    parser.add_argument("--best-params-out", type=Path, default=DEFAULT_BEST_PARAMS_PATH)
    parser.add_argument("--history-plot", type=Path, default=DEFAULT_OPTUNA_HISTORY_PLOT)
    parser.add_argument("--importance-plot", type=Path, default=DEFAULT_OPTUNA_IMPORTANCE_PLOT)
    parser.add_argument("--oof-tuned-out", type=Path, default=DEFAULT_OOF_TUNED_PATH)
    parser.add_argument("--summary-tuned-out", type=Path, default=DEFAULT_TUNED_SUMMARY_PATH)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.final:
        summary = run_final_refit(
            features_train_path=args.features_train_path,
            folds_path=args.folds_path,
            categories_path=args.categories_path,
            best_params_path=args.best_params_out,
            day7_summary_path=args.day7_summary_path,
            oof_tuned_out=args.oof_tuned_out,
            summary_tuned_out=args.summary_tuned_out,
            mlruns_dir=args.mlruns_dir,
        )
        _print_final_summary(summary, args)
        return 0

    best_payload = run_tuning_study(
        features_train_path=args.features_train_path,
        folds_path=args.folds_path,
        categories_path=args.categories_path,
        db_path=args.db_path,
        trials_csv=args.trials_csv,
        best_params_out=args.best_params_out,
        history_plot_out=args.history_plot,
        importance_plot_out=args.importance_plot,
        mlruns_dir=args.mlruns_dir,
        n_trials=args.n_trials,
        timeout_hours=args.timeout_hours,
    )
    _print_tuning_summary(best_payload, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
