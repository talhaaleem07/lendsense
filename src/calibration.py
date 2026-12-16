"""Cross-validated probability calibration for tuned XGBoost (Day 10).

Reads ONLY the TARGET column from data/features_train.parquet (pyarrow
columns=["TARGET"]), models/oof_xgb_tuned.npy, and models/cv_folds.npy.
Held-out test parquets are never opened or referenced, and no existing Day 4-9
artifacts in models/ are modified.

Usage:
    python -m src.calibration
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.features import DEFAULT_FEATURES_TRAIN_PATH, _get_peak_rss_mb
from src.xgb_cv import DEFAULT_FOLDS_PATH

SEED = 42
N_BINS = 10
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_RAW_OOF_PATH = PROJECT_ROOT / "models" / "oof_xgb_tuned.npy"
DEFAULT_CALIBRATOR_OUT_PATH = PROJECT_ROOT / "models" / "calibrator_isotonic.joblib"
DEFAULT_CALIBRATED_OOF_OUT_PATH = PROJECT_ROOT / "models" / "oof_xgb_calibrated.npy"
DEFAULT_CALIBRATION_SUMMARY_PATH = PROJECT_ROOT / "models" / "calibration_summary.json"
DEFAULT_RELIABILITY_PLOT_PATH = PROJECT_ROOT / "reports" / "30_reliability_before_after.png"


class PlattCalibrator:
    """Logistic regression on the logit of raw probabilities (Platt scaling)."""

    def __init__(self, eps: float = 1e-6, c_reg: float = 1e6) -> None:
        self.eps = float(eps)
        self.c_reg = float(c_reg)
        self.lr_ = LogisticRegression(C=self.c_reg, solver="lbfgs", max_iter=1000)

    def _to_logit(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), self.eps, 1.0 - self.eps)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        X_logit = self._to_logit(probs)
        self.lr_.fit(X_logit, np.asarray(y, dtype=np.int64))
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        X_logit = self._to_logit(probs)
        return np.clip(self.lr_.predict_proba(X_logit)[:, 1], 0.0, 1.0)


def load_target_only(features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH) -> np.ndarray:
    """Load strictly the TARGET column from features_train.parquet (low RAM)."""
    table = pq.read_table(features_train_path, columns=["TARGET"])
    return table["TARGET"].to_numpy().astype(np.int64, copy=True)


def compute_ece_equal_width(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_BINS,
) -> tuple[float, list[dict[str, object]]]:
    """Compute Expected Calibration Error across equal-width probability bins in [0, 1]."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    n_total = len(y_arr)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p_arr, edges, right=False) - 1, 0, n_bins - 1)

    ece = 0.0
    rows: list[dict[str, object]] = []
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(mask.sum())
        if cnt > 0:
            mean_p = float(p_arr[mask].mean())
            act = float(y_arr[mask].mean())
            abs_err = abs(act - mean_p)
            ece += (cnt / n_total) * abs_err
        else:
            mean_p = None
            act = None
            abs_err = None
        rows.append({
            "bin": int(b + 1),
            "edge_low": float(edges[b]),
            "edge_high": float(edges[b + 1]),
            "n": cnt,
            "mean_pred": mean_p,
            "actual_rate": act,
            "abs_err": abs_err,
        })
    return float(ece), rows


def _wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_f = np.asarray(k, dtype=float)
    n_f = np.asarray(n, dtype=float)
    p = np.where(n_f > 0, k_f / n_f, np.nan)
    denom = 1.0 + (z ** 2) / n_f
    center = (p + (z ** 2) / (2.0 * n_f)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n_f)) / n_f)) / denom
    return p, np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def compute_decile_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_BINS,
) -> tuple[float, float, list[dict[str, object]]]:
    """Compute equal-frequency ECE, max decile error, and per-decile table."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    n_total = len(y_arr)

    # Rank tie-breaking handles isotonic plateaus cleanly while matching quantile deciles
    deciles = pd.qcut(pd.Series(p_arr).rank(method="first"), q=n_bins, labels=False) + 1
    grp = (
        pd.DataFrame({"decile": deciles, "pred": p_arr, "y": y_arr})
        .groupby("decile", sort=True)
        .agg(n=("y", "size"), defaults=("y", "sum"), mean_pred=("pred", "mean"))
        .reset_index()
    )
    act, lo, hi = _wilson_ci(grp["defaults"].to_numpy(), grp["n"].to_numpy())
    grp["actual_rate"] = act
    grp["ci_lo"] = lo
    grp["ci_hi"] = hi
    grp["diff_pp"] = (grp["actual_rate"] - grp["mean_pred"]) * 100.0

    ece_ef = float(np.sum((grp["n"] / n_total) * np.abs(grp["actual_rate"] - grp["mean_pred"])))
    max_decile_err = float(np.abs(grp["actual_rate"] - grp["mean_pred"]).max())

    rows: list[dict[str, object]] = []
    for _, r in grp.iterrows():
        rows.append({
            "decile": int(r["decile"]),
            "n": int(r["n"]),
            "defaults": int(r["defaults"]),
            "mean_pred": float(r["mean_pred"]),
            "actual_rate": float(r["actual_rate"]),
            "diff_pp": float(r["diff_pp"]),
            "ci_lo": float(r["ci_lo"]),
            "ci_hi": float(r["ci_hi"]),
        })
    return ece_ef, max_decile_err, rows


def evaluate_probability_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    raw_roc_auc: float | None = None,
    raw_pr_auc: float | None = None,
) -> dict[str, object]:
    """Compute Brier, log-loss, both ECEs, max decile error, ROC/PR-AUC, and decile table."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if not np.all(np.isfinite(p_arr)):
        raise AssertionError("Calibrated probabilities contain NaN or inf.")

    brier = float(brier_score_loss(y_arr, p_arr))
    ll = float(log_loss(y_arr, np.clip(p_arr, 1e-15, 1.0 - 1e-15)))
    ece_ew, ew_rows = compute_ece_equal_width(y_arr, p_arr, n_bins=N_BINS)
    ece_ef, max_dec_err, dec_rows = compute_decile_calibration(y_arr, p_arr, n_bins=N_BINS)
    roc = float(roc_auc_score(y_arr, p_arr))
    pr = float(average_precision_score(y_arr, p_arr))
    mean_p = float(p_arr.mean())
    default_rate = float(y_arr.mean())

    return {
        "brier_score": brier,
        "log_loss": ll,
        "ece_equal_width": ece_ew,
        "ece_equal_freq": ece_ef,
        "max_decile_error": max_dec_err,
        "roc_auc": roc,
        "pr_auc": pr,
        "roc_auc_delta_vs_raw": (roc - raw_roc_auc) if raw_roc_auc is not None else 0.0,
        "pr_auc_delta_vs_raw": (pr - raw_pr_auc) if raw_pr_auc is not None else 0.0,
        "mean_pred": mean_p,
        "default_rate": default_rate,
        "mean_pred_abs_diff": abs(mean_p - default_rate),
        "n_unique_values": int(np.unique(p_arr).size),
        "equal_width_bins": ew_rows,
        "deciles": dec_rows,
    }


def make_isotonic_calibrator() -> IsotonicRegression:
    """Create the roadmap IsotonicRegression calibrator bounded in [0, 1]."""
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)


def make_platt_calibrator() -> PlattCalibrator:
    """Create the Platt scaling comparison calibrator."""
    return PlattCalibrator()


def cross_validate_calibrator(
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    fold_ids: np.ndarray,
    calibrator_factory: Callable[[], object],
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Fit calibrator on 4 folds and apply to held-out fold k, pooling all 5 folds."""
    p_arr = np.asarray(raw_probs, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)
    fold_arr = np.asarray(fold_ids)

    if len(p_arr) != len(y_arr) or len(fold_arr) != len(y_arr):
        raise ValueError(f"Length mismatch: probs={len(p_arr)}, y={len(y_arr)}, folds={len(fold_arr)}")

    unique_folds = sorted(int(v) for v in np.unique(fold_arr))
    n_splits = len(unique_folds)
    if unique_folds != list(range(n_splits)):
        raise ValueError(f"Expected contiguous fold IDs 0..{n_splits - 1}, got {unique_folds}")

    calibrated_oof = np.full(len(y_arr), np.nan, dtype=np.float64)
    fold_stats: list[dict[str, object]] = []

    for fold_idx in range(n_splits):
        val_idx = np.flatnonzero(fold_arr == fold_idx)
        train_idx = np.flatnonzero(fold_arr != fold_idx)

        if np.any(fold_arr[train_idx] == fold_idx) or np.intersect1d(train_idx, val_idx).size > 0:
            raise AssertionError(f"Fold {fold_idx}: calibration train and val indices overlap.")

        cal = calibrator_factory()
        cal.fit(p_arr[train_idx], y_arr[train_idx])  # type: ignore[attr-defined]
        preds = np.clip(cal.predict(p_arr[val_idx]), 0.0, 1.0)  # type: ignore[attr-defined]
        calibrated_oof[val_idx] = preds

        fold_stats.append({
            "fold": int(fold_idx),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "val_brier": float(brier_score_loss(y_arr[val_idx], preds)),
            "val_mean_pred": float(preds.mean()),
            "val_default_rate": float(y_arr[val_idx].mean()),
        })

    if not np.all(np.isfinite(calibrated_oof)):
        raise AssertionError("Cross-validated calibrated predictions contain NaN or inf.")
    return calibrated_oof, fold_stats


def check_monotonic_on_grid(calibrator: object, n_points: int = 1001) -> dict[str, object]:
    """Verify calibrator outputs are monotone non-decreasing and bounded in [0, 1]."""
    grid = np.linspace(0.0, 1.0, n_points)
    preds = np.asarray(calibrator.predict(grid), dtype=np.float64)  # type: ignore[attr-defined]
    diffs = np.diff(preds)
    is_finite = bool(np.all(np.isfinite(preds)))
    in_bounds = bool(np.all((preds >= 0.0) & (preds <= 1.0)))
    is_monotone = bool(np.all(diffs >= -1e-12))
    if not (is_finite and in_bounds and is_monotone):
        raise AssertionError(
            f"Calibrator grid check failed: finite={is_finite}, in_bounds={in_bounds}, monotone={is_monotone}"
        )
    return {
        "grid_points": int(n_points),
        "is_finite": is_finite,
        "in_bounds_0_1": in_bounds,
        "is_monotone_non_decreasing": is_monotone,
        "min_grid_pred": float(preds.min()),
        "max_grid_pred": float(preds.max()),
    }


def plot_reliability_before_after(
    raw_metrics: dict[str, object],
    iso_metrics: dict[str, object],
    platt_metrics: dict[str, object],
    out_path: Path = DEFAULT_RELIABILITY_PLOT_PATH,
) -> Path:
    """Plot reliability diagram (equal-freq & equal-width) and decile error before/after calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), facecolor="white")

    # Left panel: Reliability diagram over 10 equal-frequency deciles + equal-width bins
    ax = axes[0]
    ax.set_facecolor("white")

    def _xy(m: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
        decs = m["deciles"]  # type: ignore[assignment]
        xs = np.array([float(r["mean_pred"]) for r in decs])  # type: ignore[index]
        ys = np.array([float(r["actual_rate"]) for r in decs])  # type: ignore[index]
        return xs, ys

    rx, ry = _xy(raw_metrics)
    ix, iy = _xy(iso_metrics)
    px, py = _xy(platt_metrics)

    max_lim = max(float(rx.max()), float(ry.max()), float(ix.max()), float(iy.max())) * 1.12
    ax.plot([0.0, max_lim], [0.0, max_lim], "k--", linewidth=1.2, alpha=0.7, label="Perfect Calibration")
    ax.plot(rx, ry, "o-", color="#7f8c8d", linewidth=1.8, markersize=5.5, label=f"Raw XGB (ECE_ef={raw_metrics['ece_equal_freq']:.4f})")
    ax.plot(ix, iy, "s-", color="#1f77b4", linewidth=2.0, markersize=5.5, label=f"Isotonic CV (ECE_ef={iso_metrics['ece_equal_freq']:.4f})")
    ax.plot(px, py, "^:", color="#e67e22", linewidth=1.6, markersize=5.0, alpha=0.85, label=f"Platt CV (ECE_ef={platt_metrics['ece_equal_freq']:.4f})")

    ax.set_xlim(0.0, max_lim)
    ax.set_ylim(0.0, max_lim)
    ax.set_xlabel("Mean Predicted Default Probability (Decile)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Observed Default Rate", fontsize=10, fontweight="bold")
    ax.set_title("Reliability Diagram (10 Equal-Frequency Deciles)", fontsize=11.5, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Right panel: Decile error (Actual - Predicted, pp)
    ax2 = axes[1]
    ax2.set_facecolor("white")
    dec_nums = np.arange(1, len(raw_metrics["deciles"]) + 1)  # type: ignore[arg-type]
    raw_err = np.array([float(r["diff_pp"]) for r in raw_metrics["deciles"]])  # type: ignore[index]
    iso_err = np.array([float(r["diff_pp"]) for r in iso_metrics["deciles"]])  # type: ignore[index]
    platt_err = np.array([float(r["diff_pp"]) for r in platt_metrics["deciles"]])  # type: ignore[index]

    w = 0.27
    ax2.axhline(0.0, color="#222222", linewidth=1.0)
    ax2.bar(dec_nums - w, raw_err, width=w, color="#7f8c8d", alpha=0.85, label="Raw XGB")
    ax2.bar(dec_nums, iso_err, width=w, color="#1f77b4", alpha=0.9, label="Isotonic CV")
    ax2.bar(dec_nums + w, platt_err, width=w, color="#e67e22", alpha=0.85, label="Platt CV")

    ax2.set_xticks(dec_nums)
    ax2.set_xlabel("Predicted Risk Decile (1 = Lowest, 10 = Highest)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Calibration Error: Actual - Predicted (pp)", fontsize=10, fontweight="bold")
    ax2.set_title("Decile Calibration Error (Before vs. After)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(loc="lower left", frameon=True, fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_calibration(
    *,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    raw_oof_path: Path = DEFAULT_RAW_OOF_PATH,
    folds_path: Path = DEFAULT_FOLDS_PATH,
    calibrator_out: Path = DEFAULT_CALIBRATOR_OUT_PATH,
    calibrated_oof_out: Path = DEFAULT_CALIBRATED_OOF_OUT_PATH,
    summary_out: Path = DEFAULT_CALIBRATION_SUMMARY_PATH,
    plot_out: Path = DEFAULT_RELIABILITY_PLOT_PATH,
) -> dict[str, object]:
    """Run honest CV evaluation of Isotonic & Platt scaling, fit final isotonic calibrator, and save artifacts."""
    t_start = time.perf_counter()

    y = load_target_only(features_train_path)
    raw_oof = np.load(raw_oof_path).astype(np.float64)
    fold_ids = np.load(folds_path)

    if len(raw_oof) != len(y) or len(fold_ids) != len(y):
        raise AssertionError(f"Alignment mismatch: y={len(y)}, raw_oof={len(raw_oof)}, folds={len(fold_ids)}")
    if not np.all(np.isfinite(raw_oof)) or np.any((raw_oof < 0.0) | (raw_oof > 1.0)):
        raise AssertionError("Raw OOF predictions contain invalid values outside [0, 1].")

    raw_metrics = evaluate_probability_metrics(y, raw_oof)
    raw_roc = float(raw_metrics["roc_auc"])
    raw_pr = float(raw_metrics["pr_auc"])

    iso_cv_oof, iso_fold_stats = cross_validate_calibrator(raw_oof, y, fold_ids, make_isotonic_calibrator)
    platt_cv_oof, platt_fold_stats = cross_validate_calibrator(raw_oof, y, fold_ids, make_platt_calibrator)

    iso_metrics = evaluate_probability_metrics(y, iso_cv_oof, raw_roc_auc=raw_roc, raw_pr_auc=raw_pr)
    platt_metrics = evaluate_probability_metrics(y, platt_cv_oof, raw_roc_auc=raw_roc, raw_pr_auc=raw_pr)

    # Choose isotonic by default; switch to Platt only if clearly better on CV Brier AND ECE
    platt_clearly_better = (
        float(platt_metrics["brier_score"]) < float(iso_metrics["brier_score"]) - 1e-4
        and float(platt_metrics["ece_equal_width"]) < float(iso_metrics["ece_equal_width"]) - 1e-4
        and float(platt_metrics["ece_equal_freq"]) < float(iso_metrics["ece_equal_freq"]) - 1e-4
    )
    chosen_method = "platt" if platt_clearly_better else "isotonic"

    brier_delta = float(iso_metrics["brier_score"]) - float(raw_metrics["brier_score"])
    ece_ew_delta = float(iso_metrics["ece_equal_width"]) - float(raw_metrics["ece_equal_width"])
    ece_ef_delta = float(iso_metrics["ece_equal_freq"]) - float(raw_metrics["ece_equal_freq"])

    if chosen_method == "isotonic":
        final_calibrator = make_isotonic_calibrator().fit(raw_oof, y)
        chosen_cv_oof = iso_cv_oof
        choice_reason = (
            f"Isotonic selected (roadmap default): CV equal-width ECE improved {raw_metrics['ece_equal_width']:.5f} -> "
            f"{iso_metrics['ece_equal_width']:.5f} and equal-freq ECE {raw_metrics['ece_equal_freq']:.5f} -> "
            f"{iso_metrics['ece_equal_freq']:.5f} (vs. Platt {platt_metrics['ece_equal_width']:.5f} / "
            f"{platt_metrics['ece_equal_freq']:.5f}). Brier score changed minimally "
            f"({raw_metrics['brier_score']:.6f} -> {iso_metrics['brier_score']:.6f}, delta {brier_delta:+.6f}) "
            f"because raw tuned XGBoost was already near-calibrated."
        )
    else:
        final_calibrator = make_platt_calibrator().fit(raw_oof, y)
        chosen_cv_oof = platt_cv_oof
        choice_reason = "Platt scaling outperformed isotonic on both CV Brier and ECE."

    grid_check = check_monotonic_on_grid(final_calibrator, n_points=1001)
    in_sample_cal = np.clip(final_calibrator.predict(raw_oof), 0.0, 1.0)
    if not np.all(np.isfinite(in_sample_cal)):
        raise AssertionError("Final calibrator produced NaN or inf on train OOF.")

    calibrator_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_calibrator, calibrator_out)

    calibrated_oof_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(calibrated_oof_out, chosen_cv_oof)

    plot_reliability_before_after(raw_metrics, iso_metrics, platt_metrics, out_path=plot_out)

    elapsed_s = float(time.perf_counter() - t_start)
    peak_rss = _get_peak_rss_mb()

    summary = {
        "model": "xgboost_tuned",
        "seed": SEED,
        "n_rows": int(len(y)),
        "default_rate": float(y.mean()),
        "chosen_calibrator": chosen_method,
        "choice_reason": choice_reason,
        "brier_meaningful_improvement": bool(brier_delta < -1e-4),
        "ece_meaningful_improvement": bool(ece_ew_delta < -5e-4 or ece_ef_delta < -5e-4),
        "raw": raw_metrics,
        "isotonic_cv": iso_metrics,
        "platt_cv": platt_metrics,
        "isotonic_fold_stats": iso_fold_stats,
        "platt_fold_stats": platt_fold_stats,
        "final_calibrator_grid_check": grid_check,
        "final_calibrator_n_unique_train_outputs": int(np.unique(in_sample_cal).size),
        "final_calibrator_train_mean_pred": float(in_sample_cal.mean()),
        "known_limitation": (
            "The calibrator is learned from 5-fold out-of-fold predictions (~80%*90% training rows per fold), "
            "whereas the Day 11 final model is trained on 100% of the training data (~1676 trees), so raw "
            "score calibration may shift slightly; the true test is the one-time Day 11 held-out evaluation "
            "with this calibrator and thresholds frozen."
        ),
        "artifacts": {
            "calibrator_joblib": str(calibrator_out),
            "calibrated_cv_oof_npy": str(calibrated_oof_out),
            "reliability_plot": str(plot_out),
        },
        "runtime_seconds": round(elapsed_s, 3),
        "peak_rss_mb": round(peak_rss, 1) if peak_rss is not None else None,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    del y, raw_oof, fold_ids, iso_cv_oof, platt_cv_oof, in_sample_cal
    gc.collect()
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 10 CV calibration evaluation and final isotonic calibrator.")
    parser.add_argument("--features-train-path", type=Path, default=DEFAULT_FEATURES_TRAIN_PATH)
    parser.add_argument("--raw-oof-path", type=Path, default=DEFAULT_RAW_OOF_PATH)
    parser.add_argument("--folds-path", type=Path, default=DEFAULT_FOLDS_PATH)
    parser.add_argument("--calibrator-out", type=Path, default=DEFAULT_CALIBRATOR_OUT_PATH)
    parser.add_argument("--calibrated-oof-out", type=Path, default=DEFAULT_CALIBRATED_OOF_OUT_PATH)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_CALIBRATION_SUMMARY_PATH)
    parser.add_argument("--plot-out", type=Path, default=DEFAULT_RELIABILITY_PLOT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_calibration(
        features_train_path=args.features_train_path,
        raw_oof_path=args.raw_oof_path,
        folds_path=args.folds_path,
        calibrator_out=args.calibrator_out,
        calibrated_oof_out=args.calibrated_oof_out,
        summary_out=args.summary_out,
        plot_out=args.plot_out,
    )

    print("=== Day 10 Cross-Validated Probability Calibration ===", flush=True)
    print(f"Rows: {summary['n_rows']:,} | Train default rate: {summary['default_rate']:.6f}", flush=True)
    print(
        f"{'Method':14s} | {'Brier':8s} | {'LogLoss':8s} | {'ECE(EW)':8s} | {'ECE(EF)':8s} | "
        f"{'MaxDec(pp)':10s} | {'ROC-AUC':8s} | {'PR-AUC':8s} | {'MeanPred':8s}",
        flush=True,
    )
    for key, label in (("raw", "Raw XGB"), ("isotonic_cv", "Isotonic (CV)"), ("platt_cv", "Platt (CV)")):
        m = summary[key]  # type: ignore[index]
        print(
            f"{label:14s} | {m['brier_score']:.6f} | {m['log_loss']:.6f} | "
            f"{m['ece_equal_width']:.6f} | {m['ece_equal_freq']:.6f} | "
            f"{m['max_decile_error']*100:10.3f} | {m['roc_auc']:.6f} | "
            f"{m['pr_auc']:.6f} | {m['mean_pred']:.6f}",
            flush=True,
        )

    iso_m = summary["isotonic_cv"]  # type: ignore[index]
    print(
        f"\nAUC change (Isotonic CV vs Raw): ROC {iso_m['roc_auc_delta_vs_raw']:+.6f} | "
        f"PR {iso_m['pr_auc_delta_vs_raw']:+.6f}",
        flush=True,
    )
    print(f"Chosen calibrator : {summary['chosen_calibrator']} -> {args.calibrator_out}", flush=True)
    print(f"Reason            : {summary['choice_reason']}", flush=True)

    gc_chk = summary["final_calibrator_grid_check"]  # type: ignore[index]
    print(
        f"Monotone/bounds   : monotone={gc_chk['is_monotone_non_decreasing']} | "
        f"in_[0,1]={gc_chk['in_bounds_0_1']} | finite={gc_chk['is_finite']} | "
        f"unique_train_levels={summary['final_calibrator_n_unique_train_outputs']}",
        flush=True,
    )

    print("\n=== Decile Calibration Table (Raw vs Isotonic CV) ===", flush=True)
    for r_raw, r_iso in zip(summary["raw"]["deciles"], summary["isotonic_cv"]["deciles"]):  # type: ignore[index]
        print(
            f"  Decile {r_iso['decile']:2d} (n={r_iso['n']:,}): "
            f"Raw pred={r_raw['mean_pred']:.4%} act={r_raw['actual_rate']:.4%} ({r_raw['diff_pp']:+.2f}pp) | "
            f"IsoCV pred={r_iso['mean_pred']:.4%} act={r_iso['actual_rate']:.4%} ({r_iso['diff_pp']:+.2f}pp)",
            flush=True,
        )

    print(f"\nSaved plot        : {args.plot_out}", flush=True)
    print(f"Saved summary     : {args.summary_out}", flush=True)
    print(f"Runtime / RSS     : {summary['runtime_seconds']:.2f}s | {summary['peak_rss_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
