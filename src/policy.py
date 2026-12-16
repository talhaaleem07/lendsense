"""Cost-based three-zone decision policy on calibrated probabilities (Day 10).

Reads ONLY TARGET from data/features_train.parquet, calibrated OOF probabilities
(models/oof_xgb_calibrated.npy, or computes CV isotonic calibration on the fly),
and models/cv_folds.npy. Held-out test parquets are never opened or referenced.

Usage:
    python -m src.policy
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import (
    DEFAULT_CALIBRATED_OOF_OUT_PATH,
    DEFAULT_CALIBRATOR_OUT_PATH,
    DEFAULT_RAW_OOF_PATH,
    SEED,
    cross_validate_calibrator,
    load_target_only,
    make_isotonic_calibrator,
)
from src.features import DEFAULT_FEATURES_TRAIN_PATH, _get_peak_rss_mb
from src.xgb_cv import DEFAULT_FOLDS_PATH

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_POLICY_THRESHOLDS_PATH = PROJECT_ROOT / "models" / "policy_thresholds.json"
DEFAULT_POLICY_SUMMARY_PATH = PROJECT_ROOT / "models" / "policy_summary.json"
DEFAULT_SENSITIVITY_CSV_PATH = PROJECT_ROOT / "reports" / "policy_sensitivity.csv"
DEFAULT_COST_CURVE_PLOT = PROJECT_ROOT / "reports" / "31_cost_vs_threshold.png"
DEFAULT_ZONES_PLOT = PROJECT_ROOT / "reports" / "32_decision_zones.png"
DEFAULT_SENSITIVITY_PLOT = PROJECT_ROOT / "reports" / "33_policy_sensitivity.png"

DEFAULT_QUANTILE_GRID_SIZE = 401

# Documented cost assumptions (configurable via dict or JSON)
DEFAULT_COST_CONFIG: dict[str, float] = {
    "C_FN": 5.0,
    "C_FP": 1.0,
    "C_REVIEW": 0.5,
    "review_capacity": 0.15,
}


def theoretical_single_cutoff(cost_config: dict[str, float] | None = None) -> float:
    """Return theoretical cost-optimal single cutoff p* = C_FP / (C_FP + C_FN)."""
    cfg = dict(DEFAULT_COST_CONFIG)
    if cost_config:
        cfg.update(cost_config)
    c_fp = float(cfg["C_FP"])
    c_fn = float(cfg["C_FN"])
    if c_fp < 0.0 or c_fn <= 0.0 or (c_fp + c_fn) <= 0.0:
        raise ValueError(f"Invalid cost parameters: C_FP={c_fp}, C_FN={c_fn}")
    return float(c_fp / (c_fp + c_fn))


def _extract_thresholds(thresholds: tuple[float, float] | dict[str, Any] | None) -> tuple[float, float]:
    """Resolve (t_low, t_high) from tuple, policy dict, or saved JSON."""
    if thresholds is None:
        payload = load_policy_thresholds(DEFAULT_POLICY_THRESHOLDS_PATH)
        return float(payload["t_low"]), float(payload["t_high"])
    if isinstance(thresholds, dict):
        return float(thresholds["t_low"]), float(thresholds["t_high"])
    if len(thresholds) != 2:
        raise ValueError(f"Expected (t_low, t_high), got {thresholds}")
    return float(thresholds[0]), float(thresholds[1])


def apply_policy(
    p_calibrated: float | np.ndarray | list[float] | pd.Series,
    thresholds: tuple[float, float] | dict[str, Any] | None = None,
) -> str | np.ndarray:
    """Map calibrated probability(s) to 'approve', 'review', or 'reject'."""
    t_low, t_high = _extract_thresholds(thresholds)
    if not (0.0 <= t_low <= t_high <= 1.0):
        raise ValueError(f"Invalid thresholds: t_low={t_low}, t_high={t_high}")

    if np.ndim(p_calibrated) == 0:
        val = float(p_calibrated)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite probability passed to apply_policy: {val}")
        if val < t_low:
            return "approve"
        if val < t_high:
            return "review"
        return "reject"

    p_arr = np.asarray(p_calibrated, dtype=np.float64)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("Non-finite probabilities passed to apply_policy().")

    decisions = np.full(p_arr.shape, "reject", dtype="<U7")
    decisions[p_arr < t_high] = "review"
    decisions[p_arr < t_low] = "approve"
    return decisions


def risk_band(
    p_calibrated: float | np.ndarray | list[float] | pd.Series,
    thresholds: tuple[float, float] | dict[str, Any] | None = None,
) -> str | np.ndarray:
    """Map calibrated probability(s) to 'low', 'medium', or 'high' risk bands."""
    t_low, t_high = _extract_thresholds(thresholds)
    if not (0.0 <= t_low <= t_high <= 1.0):
        raise ValueError(f"Invalid thresholds: t_low={t_low}, t_high={t_high}")

    if np.ndim(p_calibrated) == 0:
        val = float(p_calibrated)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite probability passed to risk_band: {val}")
        if val < t_low:
            return "low"
        if val < t_high:
            return "medium"
        return "high"

    p_arr = np.asarray(p_calibrated, dtype=np.float64)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("Non-finite probabilities passed to risk_band().")

    bands = np.full(p_arr.shape, "high", dtype="<U6")
    bands[p_arr < t_high] = "medium"
    bands[p_arr < t_low] = "low"
    return bands


def evaluate_policy_cost(
    y_true: np.ndarray,
    p_calibrated: np.ndarray,
    t_low: float,
    t_high: float,
    cost_config: dict[str, float] | None = None,
) -> dict[str, object]:
    """Compute realized cost, zone shares, default rates, capture rate, and confusion counts."""
    cfg = dict(DEFAULT_COST_CONFIG)
    if cost_config:
        cfg.update(cost_config)
    c_fn = float(cfg["C_FN"])
    c_fp = float(cfg["C_FP"])
    c_rev = float(cfg["C_REVIEW"])

    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(p_calibrated, dtype=np.float64)
    n_total = len(y_arr)
    if n_total == 0:
        raise ValueError("Cannot evaluate policy on empty array.")

    approve_mask = p_arr < t_low
    review_mask = (p_arr >= t_low) & (p_arr < t_high)
    reject_mask = p_arr >= t_high

    n_app = int(approve_mask.sum())
    n_rev = int(review_mask.sum())
    n_rej = int(reject_mask.sum())

    app_pos = int(y_arr[approve_mask].sum()) if n_app > 0 else 0
    app_neg = n_app - app_pos
    rev_pos = int(y_arr[review_mask].sum()) if n_rev > 0 else 0
    rev_neg = n_rev - rev_pos
    rej_pos = int(y_arr[reject_mask].sum()) if n_rej > 0 else 0
    rej_neg = n_rej - rej_pos

    total_cost = (c_fn * app_pos) + (c_rev * n_rev) + (c_fp * rej_neg)
    per_app_cost = total_cost / n_total

    total_pos = int(y_arr.sum())
    captured_pos = rev_pos + rej_pos
    capture_rate = (captured_pos / total_pos) if total_pos > 0 else 0.0

    # Effective confusion matrix treating manual review as perfectly resolved
    tn_eff = app_neg + rev_neg
    fp_eff = rej_neg
    fn_eff = app_pos
    tp_eff = rej_pos + rev_pos

    return {
        "t_low": float(t_low),
        "t_high": float(t_high),
        "n_total": n_total,
        "total_cost": float(total_cost),
        "per_applicant_cost": float(per_app_cost),
        "defaulter_capture_share": float(capture_rate),
        "zones": {
            "approve": {
                "count": n_app,
                "share": float(n_app / n_total),
                "defaults": app_pos,
                "non_defaults": app_neg,
                "default_rate": float(app_pos / n_app) if n_app > 0 else None,
                "cost": float(c_fn * app_pos),
            },
            "review": {
                "count": n_rev,
                "share": float(n_rev / n_total),
                "defaults": rev_pos,
                "non_defaults": rev_neg,
                "default_rate": float(rev_pos / n_rev) if n_rev > 0 else None,
                "cost": float(c_rev * n_rev),
            },
            "reject": {
                "count": n_rej,
                "share": float(n_rej / n_total),
                "defaults": rej_pos,
                "non_defaults": rej_neg,
                "default_rate": float(rej_pos / n_rej) if n_rej > 0 else None,
                "cost": float(c_fp * rej_neg),
            },
        },
        "confusion_matrix_effective_perfect_review": {
            "tn": int(tn_eff),
            "fp": int(fp_eff),
            "fn": int(fn_eff),
            "tp": int(tp_eff),
        },
        "confusion_matrix_auto_decisions_only": {
            "approve_tn": int(app_neg),
            "approve_fn": int(app_pos),
            "reject_fp": int(rej_neg),
            "reject_tp": int(rej_pos),
            "review_resolved_neg": int(rev_neg),
            "review_resolved_pos": int(rev_pos),
        },
    }


def find_optimal_thresholds(
    y_true: np.ndarray,
    p_calibrated: np.ndarray,
    *,
    c_fn: float = DEFAULT_COST_CONFIG["C_FN"],
    c_fp: float = DEFAULT_COST_CONFIG["C_FP"],
    c_review: float = DEFAULT_COST_CONFIG["C_REVIEW"],
    review_capacity: float = DEFAULT_COST_CONFIG["review_capacity"],
    n_quantiles: int = DEFAULT_QUANTILE_GRID_SIZE,
) -> dict[str, object]:
    """Find (t_low, t_high) minimizing total cost subject to review_share <= review_capacity."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(p_calibrated, dtype=np.float64)
    n_total = len(y_arr)
    if n_total == 0:
        raise ValueError("Empty input to find_optimal_thresholds().")

    order = np.argsort(p_arr, kind="mergesort")
    p_sorted = p_arr[order]
    y_sorted = y_arr[order]

    cum_pos = np.concatenate(([0], np.cumsum(y_sorted)))
    cum_neg = np.concatenate(([0], np.cumsum(1 - y_sorted)))
    total_neg = int(cum_neg[-1])

    q_grid = np.quantile(p_sorted, np.linspace(0.0, 1.0, n_quantiles))
    u_vals = np.unique(p_sorted)
    if len(u_vals) <= 300:
        candidates = np.unique(np.concatenate([q_grid, u_vals, [min(1.0, float(u_vals[-1]) + 1e-6)]]))
    else:
        candidates = np.unique(np.concatenate([q_grid, [min(1.0, float(p_sorted[-1]) + 1e-6)]]))

    candidates = np.clip(candidates, 0.0, 1.0)
    idx = np.searchsorted(p_sorted, candidates, side="left")
    unique_idx, first_pos = np.unique(idx, return_index=True)
    unique_cand = candidates[first_pos]

    best_cost = float("inf")
    best_t_low = float(unique_cand[0])
    best_t_high = float(unique_cand[0])

    cap_limit = float(review_capacity) + 1e-12
    for a in range(len(unique_idx)):
        i_low = int(unique_idx[a])
        tl = float(unique_cand[a])
        app_cost = float(c_fn) * float(cum_pos[i_low])

        for b in range(a, len(unique_idx)):
            i_high = int(unique_idx[b])
            rev_cnt = i_high - i_low
            if (rev_cnt / n_total) > cap_limit:
                break
            th = float(unique_cand[b])
            rej_cost = float(c_fp) * float(total_neg - cum_neg[i_high])
            tot_cost = app_cost + float(c_review) * float(rev_cnt) + rej_cost
            if tot_cost < best_cost - 1e-12:
                best_cost = tot_cost
                best_t_low = tl
                best_t_high = th

    # If review_capacity > 0 and review zone collapsed to empty while strictly interior cutoffs tie, keep ordered bounds
    eval_res = evaluate_policy_cost(
        y_arr,
        p_arr,
        best_t_low,
        best_t_high,
        {"C_FN": c_fn, "C_FP": c_fp, "C_REVIEW": c_review, "review_capacity": review_capacity},
    )
    eval_res["grid_resolution_quantiles"] = int(n_quantiles)
    eval_res["n_candidate_cutoffs"] = int(len(unique_cand))
    return eval_res


def cross_validate_policy(
    y_true: np.ndarray,
    p_calibrated: np.ndarray,
    fold_ids: np.ndarray,
    *,
    c_fn: float = DEFAULT_COST_CONFIG["C_FN"],
    c_fp: float = DEFAULT_COST_CONFIG["C_FP"],
    c_review: float = DEFAULT_COST_CONFIG["C_REVIEW"],
    review_capacity: float = DEFAULT_COST_CONFIG["review_capacity"],
    n_quantiles: int = DEFAULT_QUANTILE_GRID_SIZE,
) -> dict[str, object]:
    """Fit thresholds on 4 folds and evaluate realized cost on held-out fold k."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(p_calibrated, dtype=np.float64)
    fold_arr = np.asarray(fold_ids)

    unique_folds = sorted(int(v) for v in np.unique(fold_arr))
    n_splits = len(unique_folds)
    if unique_folds != list(range(n_splits)):
        raise ValueError(f"Expected contiguous fold IDs 0..{n_splits - 1}, got {unique_folds}")

    fold_rows: list[dict[str, object]] = []
    total_cost_pooled = 0.0
    total_n_pooled = 0

    for fold_idx in range(n_splits):
        val_idx = np.flatnonzero(fold_arr == fold_idx)
        train_idx = np.flatnonzero(fold_arr != fold_idx)
        if np.any(fold_arr[train_idx] == fold_idx) or np.intersect1d(train_idx, val_idx).size > 0:
            raise AssertionError(f"Fold {fold_idx}: policy train and val indices overlap.")

        train_opt = find_optimal_thresholds(
            y_arr[train_idx],
            p_arr[train_idx],
            c_fn=c_fn,
            c_fp=c_fp,
            c_review=c_review,
            review_capacity=review_capacity,
            n_quantiles=n_quantiles,
        )
        t_low = float(train_opt["t_low"])
        t_high = float(train_opt["t_high"])

        val_eval = evaluate_policy_cost(
            y_arr[val_idx],
            p_arr[val_idx],
            t_low,
            t_high,
            {"C_FN": c_fn, "C_FP": c_fp, "C_REVIEW": c_review, "review_capacity": review_capacity},
        )
        total_cost_pooled += float(val_eval["total_cost"])
        total_n_pooled += int(val_eval["n_total"])
        fold_rows.append({
            "fold": int(fold_idx),
            "t_low": t_low,
            "t_high": t_high,
            "val_per_applicant_cost": float(val_eval["per_applicant_cost"]),
            "val_approve_share": float(val_eval["zones"]["approve"]["share"]),  # type: ignore[index]
            "val_review_share": float(val_eval["zones"]["review"]["share"]),  # type: ignore[index]
            "val_reject_share": float(val_eval["zones"]["reject"]["share"]),  # type: ignore[index]
            "val_capture_share": float(val_eval["defaulter_capture_share"]),
        })

    costs = [float(r["val_per_applicant_cost"]) for r in fold_rows]
    rev_shares = [float(r["val_review_share"]) for r in fold_rows]
    return {
        "pooled_per_applicant_cost": float(total_cost_pooled / total_n_pooled),
        "pooled_total_cost": float(total_cost_pooled),
        "fold_cost_mean": float(np.mean(costs)),
        "fold_cost_std": float(np.std(costs, ddof=1)) if n_splits > 1 else 0.0,
        "fold_cost_min": float(np.min(costs)),
        "fold_cost_max": float(np.max(costs)),
        "fold_review_share_mean": float(np.mean(rev_shares)),
        "fold_metrics": fold_rows,
    }


def evaluate_baselines(
    y_true: np.ndarray,
    p_calibrated: np.ndarray,
    fold_ids: np.ndarray,
    *,
    c_fn: float = DEFAULT_COST_CONFIG["C_FN"],
    c_fp: float = DEFAULT_COST_CONFIG["C_FP"],
    c_review: float = DEFAULT_COST_CONFIG["C_REVIEW"],
    n_quantiles: int = DEFAULT_QUANTILE_GRID_SIZE,
) -> dict[str, object]:
    """Compute approve-all, reject-all, theoretical single cutoff, and empirical single cutoff baselines."""
    cfg = {"C_FN": c_fn, "C_FP": c_fp, "C_REVIEW": c_review, "review_capacity": 0.0}
    p_star = theoretical_single_cutoff(cfg)

    approve_all = evaluate_policy_cost(y_true, p_calibrated, 1.0 + 1e-6, 1.0 + 1e-6, cfg)
    reject_all = evaluate_policy_cost(y_true, p_calibrated, 0.0, 0.0, cfg)
    single_theo = evaluate_policy_cost(y_true, p_calibrated, p_star, p_star, cfg)
    single_emp = find_optimal_thresholds(
        y_true,
        p_calibrated,
        c_fn=c_fn,
        c_fp=c_fp,
        c_review=c_review,
        review_capacity=0.0,
        n_quantiles=n_quantiles,
    )
    single_emp_cv = cross_validate_policy(
        y_true,
        p_calibrated,
        fold_ids,
        c_fn=c_fn,
        c_fp=c_fp,
        c_review=c_review,
        review_capacity=0.0,
        n_quantiles=n_quantiles,
    )
    return {
        "approve_everyone": {
            "per_applicant_cost": float(approve_all["per_applicant_cost"]),
            "total_cost": float(approve_all["total_cost"]),
        },
        "reject_everyone": {
            "per_applicant_cost": float(reject_all["per_applicant_cost"]),
            "total_cost": float(reject_all["total_cost"]),
        },
        "single_theoretical_cutoff": {
            "cutoff": float(p_star),
            "per_applicant_cost": float(single_theo["per_applicant_cost"]),
            "total_cost": float(single_theo["total_cost"]),
            "reject_share": float(single_theo["zones"]["reject"]["share"]),  # type: ignore[index]
        },
        "single_empirical_cutoff_no_review": {
            "cutoff": float(single_emp["t_low"]),
            "per_applicant_cost": float(single_emp["per_applicant_cost"]),
            "total_cost": float(single_emp["total_cost"]),
            "cv_pooled_per_applicant_cost": float(single_emp_cv["pooled_per_applicant_cost"]),
            "reject_share": float(single_emp["zones"]["reject"]["share"]),  # type: ignore[index]
        },
    }


def run_sensitivity_analysis(
    y_true: np.ndarray,
    p_calibrated: np.ndarray,
    fold_ids: np.ndarray,
    *,
    c_fp: float = DEFAULT_COST_CONFIG["C_FP"],
    c_review: float = DEFAULT_COST_CONFIG["C_REVIEW"],
    cost_ratios: tuple[float, ...] = (3.0, 5.0, 10.0),
    capacities: tuple[float, ...] = (0.10, 0.15, 0.20),
    n_quantiles: int = DEFAULT_QUANTILE_GRID_SIZE,
    out_csv: Path = DEFAULT_SENSITIVITY_CSV_PATH,
) -> pd.DataFrame:
    """Run grid over C_FN/C_FP in {3, 5, 10} and review capacity in {10%, 15%, 20%}."""
    rows: list[dict[str, object]] = []
    for ratio in cost_ratios:
        c_fn = float(ratio) * float(c_fp)
        for cap in capacities:
            opt_all = find_optimal_thresholds(
                y_true,
                p_calibrated,
                c_fn=c_fn,
                c_fp=c_fp,
                c_review=c_review,
                review_capacity=cap,
                n_quantiles=n_quantiles,
            )
            cv_res = cross_validate_policy(
                y_true,
                p_calibrated,
                fold_ids,
                c_fn=c_fn,
                c_fp=c_fp,
                c_review=c_review,
                review_capacity=cap,
                n_quantiles=n_quantiles,
            )
            single_opt = find_optimal_thresholds(
                y_true,
                p_calibrated,
                c_fn=c_fn,
                c_fp=c_fp,
                c_review=c_review,
                review_capacity=0.0,
                n_quantiles=n_quantiles,
            )
            rows.append({
                "c_fn_over_c_fp": float(ratio),
                "c_fn": float(c_fn),
                "c_fp": float(c_fp),
                "c_review": float(c_review),
                "review_capacity": float(cap),
                "t_low": float(opt_all["t_low"]),
                "t_high": float(opt_all["t_high"]),
                "approve_share": float(opt_all["zones"]["approve"]["share"]),  # type: ignore[index]
                "review_share": float(opt_all["zones"]["review"]["share"]),  # type: ignore[index]
                "reject_share": float(opt_all["zones"]["reject"]["share"]),  # type: ignore[index]
                "per_applicant_cost": float(opt_all["per_applicant_cost"]),
                "cv_per_applicant_cost": float(cv_res["pooled_per_applicant_cost"]),
                "single_cutoff_cost": float(single_opt["per_applicant_cost"]),
                "savings_vs_single_cutoff": float(single_opt["per_applicant_cost"]) - float(opt_all["per_applicant_cost"]),
                "defaulter_capture_share": float(opt_all["defaulter_capture_share"]),
            })

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def save_policy_thresholds(payload: dict[str, Any], path: Path = DEFAULT_POLICY_THRESHOLDS_PATH) -> Path:
    """Save chosen policy thresholds, cost config, risk bands, and metadata to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def load_policy_thresholds(path: Path = DEFAULT_POLICY_THRESHOLDS_PATH) -> dict[str, Any]:
    """Load saved policy thresholds JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_cost_vs_threshold(
    y_true: np.ndarray,
    p_calibrated: np.ndarray,
    *,
    p_star: float,
    empirical_single: dict[str, object],
    three_zone_opt: dict[str, object],
    cost_config: dict[str, float],
    out_path: Path = DEFAULT_COST_CURVE_PLOT,
) -> Path:
    """Plot single-threshold expected cost curve vs cutoff and compare with 3-zone policy."""
    cutoffs = np.linspace(0.01, 0.60, 180)
    cfg_no_rev = {**cost_config, "review_capacity": 0.0}
    costs = [float(evaluate_policy_cost(y_true, p_calibrated, float(t), float(t), cfg_no_rev)["per_applicant_cost"]) for t in cutoffs]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), facecolor="white")
    ax.set_facecolor("white")

    ax.plot(cutoffs, costs, color="#2b5c8f", linewidth=2.0, label="Single-Threshold Policy (No Review)")
    ax.axvline(p_star, color="#7f8c8d", linestyle="--", linewidth=1.4, label=f"Theoretical p* = {p_star:.4f} (1/6)")
    emp_cut = float(empirical_single["t_low"])
    emp_cost = float(empirical_single["per_applicant_cost"])
    ax.scatter([emp_cut], [emp_cost], color="#d62728", s=70, zorder=5, label=f"Empirical Single Best ({emp_cut:.4f}, cost={emp_cost:.4f})")

    z3_cost = float(three_zone_opt["per_applicant_cost"])
    ax.axhline(
        z3_cost,
        color="#2e7d32",
        linestyle="-.",
        linewidth=1.8,
        label=f"3-Zone Policy (cap=15%, cost={z3_cost:.4f})",
    )

    ax.set_xlabel("Decision Probability Threshold t", fontsize=10, fontweight="bold")
    ax.set_ylabel("Expected Cost per Applicant", fontsize=10, fontweight="bold")
    ax.set_title("Expected Misclassification Cost vs. Decision Threshold (Calibrated OOF)", fontsize=12, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_decision_zones(
    p_calibrated: np.ndarray,
    three_zone_opt: dict[str, object],
    out_path: Path = DEFAULT_ZONES_PLOT,
) -> Path:
    """Plot histogram of calibrated default risk with Approve / Review / Reject zones."""
    t_low = float(three_zone_opt["t_low"])
    t_high = float(three_zone_opt["t_high"])
    zones = three_zone_opt["zones"]  # type: ignore[assignment]

    fig, ax = plt.subplots(figsize=(10.0, 5.4), facecolor="white")
    ax.set_facecolor("white")

    max_plot_x = min(1.0, max(0.55, t_high * 1.45))
    clipped = np.clip(p_calibrated, 0.0, max_plot_x)
    bins = np.linspace(0.0, max_plot_x, 56)

    ax.hist(clipped[clipped < t_low], bins=bins, color="#2ca02c", alpha=0.65, label="Approve")
    ax.hist(clipped[(clipped >= t_low) & (clipped < t_high)], bins=bins, color="#f39c12", alpha=0.75, label="Manual Review")
    ax.hist(clipped[clipped >= t_high], bins=bins, color="#d62728", alpha=0.75, label="Reject")

    ax.axvline(t_low, color="#1e7e34", linestyle="--", linewidth=1.8)
    ax.axvline(t_high, color="#a71d2a", linestyle="--", linewidth=1.8)

    ymax = ax.get_ylim()[1]
    app_z = zones["approve"]  # type: ignore[index]
    rev_z = zones["review"]  # type: ignore[index]
    rej_z = zones["reject"]  # type: ignore[index]

    ax.text(
        t_low * 0.48,
        ymax * 0.82,
        f"APPROVE (< {t_low:.3f})\n{app_z['share']:.1%} of apps\nDefault rate: {app_z['default_rate']:.2%}",
        ha="center",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#eafaf1", "edgecolor": "#2ca02c", "alpha": 0.9},
    )
    ax.text(
        (t_low + t_high) / 2.0,
        ymax * 0.62,
        f"REVIEW [{t_low:.3f}, {t_high:.3f})\n{rev_z['share']:.1%} of apps\nDefault rate: {rev_z['default_rate']:.2%}",
        ha="center",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef5e7", "edgecolor": "#f39c12", "alpha": 0.9},
    )
    ax.text(
        min(max_plot_x * 0.88, t_high + (max_plot_x - t_high) * 0.48),
        ymax * 0.42,
        f"REJECT (>= {t_high:.3f})\n{rej_z['share']:.1%} of apps\nDefault rate: {rej_z['default_rate']:.2%}",
        ha="center",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fdedec", "edgecolor": "#d62728", "alpha": 0.9},
    )

    ax.set_xlabel(f"Calibrated Default Probability (clipped at {max_plot_x:.2f} for display)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Applicant Count", fontsize=10, fontweight="bold")
    ax.set_title("Calibrated Risk Distribution & 3-Zone Underwriting Policy", fontsize=12, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_policy_sensitivity(
    sens_df: pd.DataFrame,
    out_path: Path = DEFAULT_SENSITIVITY_PLOT,
) -> Path:
    """Plot sensitivity heatmap of CV per-applicant cost and line chart vs capacity."""
    ratios = sorted(sens_df["c_fn_over_c_fp"].unique())
    caps = sorted(sens_df["review_capacity"].unique())

    pivot_cost = sens_df.pivot(index="c_fn_over_c_fp", columns="review_capacity", values="cv_per_applicant_cost").loc[ratios, caps]
    pivot_tl = sens_df.pivot(index="c_fn_over_c_fp", columns="review_capacity", values="t_low").loc[ratios, caps]
    pivot_th = sens_df.pivot(index="c_fn_over_c_fp", columns="review_capacity", values="t_high").loc[ratios, caps]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), facecolor="white")

    # Left: Heatmap with cost + threshold annotations
    ax = axes[0]
    im = ax.imshow(pivot_cost.to_numpy(), cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(caps)))
    ax.set_xticklabels([f"{c:.0%}" for c in caps], fontsize=9.5)
    ax.set_yticks(range(len(ratios)))
    ax.set_yticklabels([f"{int(r)}:1" for r in ratios], fontsize=9.5)
    ax.set_xlabel("Manual Review Capacity Cap", fontsize=10, fontweight="bold")
    ax.set_ylabel("Cost Ratio (C_FN / C_FP)", fontsize=10, fontweight="bold")
    ax.set_title("Honest CV Cost per Applicant (Sensitivity Grid)", fontsize=11.5, fontweight="bold", pad=10)

    vals = pivot_cost.to_numpy()
    mid = (vals.min() + vals.max()) / 2.0
    for i in range(len(ratios)):
        for j in range(len(caps)):
            c_val = vals[i, j]
            tl = pivot_tl.iloc[i, j]
            th = pivot_th.iloc[i, j]
            txt_color = "white" if c_val > mid else "#111111"
            ax.text(
                j,
                i,
                f"{c_val:.4f}\n[{tl:.3f}, {th:.3f})",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=txt_color,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="CV Cost / Applicant")

    # Right: Cost vs review capacity curves across cost ratios
    ax2 = axes[1]
    ax2.set_facecolor("white")
    palette = {3.0: "#2ca02c", 5.0: "#1f77b4", 10.0: "#d62728"}
    for ratio in ratios:
        sub = sens_df[sens_df["c_fn_over_c_fp"] == ratio].sort_values("review_capacity")
        cap_pct = sub["review_capacity"].to_numpy() * 100.0
        cv_costs = sub["cv_per_applicant_cost"].to_numpy()
        single_c = float(sub["single_cutoff_cost"].iloc[0])
        col = palette.get(float(ratio), "#333333")
        ax2.plot(cap_pct, cv_costs, "o-", color=col, linewidth=2.0, label=f"C_FN/C_FP={int(ratio)} (3-Zone CV)")
        ax2.axhline(single_c, color=col, linestyle=":", linewidth=1.2, alpha=0.7, label=f"C_FN/C_FP={int(ratio)} (No Review: {single_c:.3f})")

    ax2.set_xticks([c * 100.0 for c in caps])
    ax2.set_xlabel("Manual Review Capacity Cap (%)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Per-Applicant Cost", fontsize=10, fontweight="bold")
    ax2.set_title("Cost Reduction vs. Review Capacity", fontsize=11.5, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_policy(
    *,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    raw_oof_path: Path = DEFAULT_RAW_OOF_PATH,
    calibrated_oof_path: Path = DEFAULT_CALIBRATED_OOF_OUT_PATH,
    calibrator_file_name: str = DEFAULT_CALIBRATOR_OUT_PATH.name,
    folds_path: Path = DEFAULT_FOLDS_PATH,
    cost_config: dict[str, float] | None = None,
    n_quantiles: int = DEFAULT_QUANTILE_GRID_SIZE,
    thresholds_out: Path = DEFAULT_POLICY_THRESHOLDS_PATH,
    summary_out: Path = DEFAULT_POLICY_SUMMARY_PATH,
    sensitivity_csv_out: Path = DEFAULT_SENSITIVITY_CSV_PATH,
    cost_plot_out: Path = DEFAULT_COST_CURVE_PLOT,
    zones_plot_out: Path = DEFAULT_ZONES_PLOT,
    sensitivity_plot_out: Path = DEFAULT_SENSITIVITY_PLOT,
) -> dict[str, object]:
    """Derive and honestly cross-validate the Day 10 cost-based 3-zone policy."""
    t_start = time.perf_counter()
    cfg = dict(DEFAULT_COST_CONFIG)
    if cost_config:
        cfg.update(cost_config)

    y = load_target_only(features_train_path)
    fold_ids = np.load(folds_path)

    if calibrated_oof_path.exists():
        p_cal = np.load(calibrated_oof_path).astype(np.float64)
        cal_source = str(calibrated_oof_path)
    else:
        raw_oof = np.load(raw_oof_path).astype(np.float64)
        p_cal, _ = cross_validate_calibrator(raw_oof, y, fold_ids, make_isotonic_calibrator)
        cal_source = "computed_cv_isotonic_from_raw_oof"

    if len(p_cal) != len(y) or len(fold_ids) != len(y):
        raise AssertionError(f"Alignment mismatch: y={len(y)}, p_cal={len(p_cal)}, folds={len(fold_ids)}")
    if not np.all(np.isfinite(p_cal)) or np.any((p_cal < 0.0) | (p_cal > 1.0)):
        raise AssertionError("Calibrated probabilities contain invalid values outside [0, 1].")

    c_fn = float(cfg["C_FN"])
    c_fp = float(cfg["C_FP"])
    c_rev = float(cfg["C_REVIEW"])
    cap = float(cfg["review_capacity"])

    p_star = theoretical_single_cutoff(cfg)
    baselines = evaluate_baselines(
        y,
        p_cal,
        fold_ids,
        c_fn=c_fn,
        c_fp=c_fp,
        c_review=c_rev,
        n_quantiles=n_quantiles,
    )

    final_policy = find_optimal_thresholds(
        y,
        p_cal,
        c_fn=c_fn,
        c_fp=c_fp,
        c_review=c_rev,
        review_capacity=cap,
        n_quantiles=n_quantiles,
    )
    cv_policy = cross_validate_policy(
        y,
        p_cal,
        fold_ids,
        c_fn=c_fn,
        c_fp=c_fp,
        c_review=c_rev,
        review_capacity=cap,
        n_quantiles=n_quantiles,
    )

    t_low = float(final_policy["t_low"])
    t_high = float(final_policy["t_high"])
    rev_share = float(final_policy["zones"]["review"]["share"])  # type: ignore[index]
    if not (0.0 < t_low < t_high < 1.0):
        raise AssertionError(f"Threshold ordering sanity check failed: 0 < {t_low} < {t_high} < 1")
    if rev_share > cap + 1e-12:
        raise AssertionError(f"Review share {rev_share:.4f} exceeded capacity {cap:.4f}")

    final_cost = float(final_policy["per_applicant_cost"])
    baseline_costs = {
        "approve_everyone": float(baselines["approve_everyone"]["per_applicant_cost"]),  # type: ignore[index]
        "reject_everyone": float(baselines["reject_everyone"]["per_applicant_cost"]),  # type: ignore[index]
        "single_theoretical_cutoff": float(baselines["single_theoretical_cutoff"]["per_applicant_cost"]),  # type: ignore[index]
        "single_empirical_cutoff_no_review": float(baselines["single_empirical_cutoff_no_review"]["per_applicant_cost"]),  # type: ignore[index]
    }
    beats_all_baselines = all(final_cost <= v + 1e-12 for v in baseline_costs.values())
    if not beats_all_baselines:
        raise AssertionError(f"3-zone cost {final_cost:.6f} exceeded a baseline: {baseline_costs}")

    sens_df = run_sensitivity_analysis(
        y,
        p_cal,
        fold_ids,
        c_fp=c_fp,
        c_review=c_rev,
        n_quantiles=n_quantiles,
        out_csv=sensitivity_csv_out,
    )

    single_emp_res = find_optimal_thresholds(
        y,
        p_cal,
        c_fn=c_fn,
        c_fp=c_fp,
        c_review=c_rev,
        review_capacity=0.0,
        n_quantiles=n_quantiles,
    )
    plot_cost_vs_threshold(
        y,
        p_cal,
        p_star=p_star,
        empirical_single=single_emp_res,
        three_zone_opt=final_policy,
        cost_config=cfg,
        out_path=cost_plot_out,
    )
    plot_decision_zones(p_cal, final_policy, out_path=zones_plot_out)
    plot_policy_sensitivity(sens_df, out_path=sensitivity_plot_out)

    thresholds_payload: dict[str, Any] = {
        "model_name": "xgboost_tuned",
        "calibrator_file": calibrator_file_name,
        "seed": SEED,
        "date": dt.date.today().isoformat(),
        "t_low": t_low,
        "t_high": t_high,
        "theoretical_single_cutoff": p_star,
        "empirical_single_cutoff_no_review": float(single_emp_res["t_low"]),
        "costs": {
            "C_FN": c_fn,
            "C_FP": c_fp,
            "C_REVIEW": c_rev,
            "review_capacity": cap,
        },
        "assumptions": {
            "cost_units": "Approving a defaulter costs C_FN=5; rejecting a repayer costs C_FP=1; manual review costs C_REVIEW=0.5.",
            "perfect_review_idealization": "Human review is assumed to resolve the true repayment outcome with 100% accuracy.",
            "review_capacity_cap": "Manual review queue is capped at 15% of total applicants.",
        },
        "risk_bands": {
            "low": {"lt": t_low, "action": "approve"},
            "medium": {"ge": t_low, "lt": t_high, "action": "review"},
            "high": {"ge": t_high, "action": "reject"},
        },
    }
    save_policy_thresholds(thresholds_payload, thresholds_out)

    elapsed_s = float(time.perf_counter() - t_start)
    peak_rss = _get_peak_rss_mb()

    summary_payload = {
        "model_name": "xgboost_tuned",
        "seed": SEED,
        "calibrated_oof_source": cal_source,
        "n_rows": int(len(y)),
        "default_rate": float(y.mean()),
        "costs": thresholds_payload["costs"],
        "assumptions": thresholds_payload["assumptions"],
        "theoretical_single_cutoff": p_star,
        "baselines": baselines,
        "final_policy_all_oof": final_policy,
        "cv_honest_policy": cv_policy,
        "sanity_checks": {
            "thresholds_strictly_ordered_0_1": bool(0.0 < t_low < t_high < 1.0),
            "review_share_within_capacity": bool(rev_share <= cap + 1e-12),
            "beats_or_ties_all_baselines": beats_all_baselines,
        },
        "sensitivity_table": sens_df.to_dict(orient="records"),
        "artifacts": {
            "policy_thresholds_json": str(thresholds_out),
            "sensitivity_csv": str(sensitivity_csv_out),
            "cost_curve_plot": str(cost_plot_out),
            "decision_zones_plot": str(zones_plot_out),
            "sensitivity_plot": str(sensitivity_plot_out),
        },
        "runtime_seconds": round(elapsed_s, 3),
        "peak_rss_mb": round(peak_rss, 1) if peak_rss is not None else None,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    del y, fold_ids, p_cal
    gc.collect()
    return summary_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 10 cost-based 3-zone policy optimization & CV evaluation.")
    parser.add_argument("--features-train-path", type=Path, default=DEFAULT_FEATURES_TRAIN_PATH)
    parser.add_argument("--raw-oof-path", type=Path, default=DEFAULT_RAW_OOF_PATH)
    parser.add_argument("--calibrated-oof-path", type=Path, default=DEFAULT_CALIBRATED_OOF_OUT_PATH)
    parser.add_argument("--folds-path", type=Path, default=DEFAULT_FOLDS_PATH)
    parser.add_argument("--n-quantiles", type=int, default=DEFAULT_QUANTILE_GRID_SIZE)
    parser.add_argument("--thresholds-out", type=Path, default=DEFAULT_POLICY_THRESHOLDS_PATH)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_POLICY_SUMMARY_PATH)
    parser.add_argument("--sensitivity-csv-out", type=Path, default=DEFAULT_SENSITIVITY_CSV_PATH)
    parser.add_argument("--cost-plot-out", type=Path, default=DEFAULT_COST_CURVE_PLOT)
    parser.add_argument("--zones-plot-out", type=Path, default=DEFAULT_ZONES_PLOT)
    parser.add_argument("--sensitivity-plot-out", type=Path, default=DEFAULT_SENSITIVITY_PLOT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_policy(
        features_train_path=args.features_train_path,
        raw_oof_path=args.raw_oof_path,
        calibrated_oof_path=args.calibrated_oof_path,
        folds_path=args.folds_path,
        n_quantiles=args.n_quantiles,
        thresholds_out=args.thresholds_out,
        summary_out=args.summary_out,
        sensitivity_csv_out=args.sensitivity_csv_out,
        cost_plot_out=args.cost_plot_out,
        zones_plot_out=args.zones_plot_out,
        sensitivity_plot_out=args.sensitivity_plot_out,
    )

    fp = summary["final_policy_all_oof"]  # type: ignore[index]
    cvp = summary["cv_honest_policy"]  # type: ignore[index]
    bl = summary["baselines"]  # type: ignore[index]

    print("=== Day 10 Cost-Based 3-Zone Underwriting Policy ===", flush=True)
    print(f"Costs (ASSUMPTIONS): C_FN={summary['costs']['C_FN']} | C_FP={summary['costs']['C_FP']} | C_REVIEW={summary['costs']['C_REVIEW']} | cap={summary['costs']['review_capacity']:.0%}", flush=True)  # type: ignore[index]
    print(
        f"Thresholds         : t_low={fp['t_low']:.6f}, t_high={fp['t_high']:.6f} "
        f"(grid_quantiles={fp['grid_resolution_quantiles']}, candidates={fp['n_candidate_cutoffs']})",
        flush=True,
    )
    print("\n--- Zones (All OOF Calibrated) ---")
    for zname in ("approve", "review", "reject"):
        z = fp["zones"][zname]  # type: ignore[index]
        dr_str = f"{z['default_rate']:.2%}" if z["default_rate"] is not None else "N/A"
        print(f"  {zname:8s}: n={z['count']:7,d} ({z['share']:6.2%}) | actual default rate={dr_str} | cost={z['cost']:9.1f}", flush=True)

    print(
        f"Total / Per-App Cost : {fp['total_cost']:,.1f} / {fp['per_applicant_cost']:.6f} | "
        f"Defaulter capture (review+reject) = {fp['defaulter_capture_share']:.2%}",
        flush=True,
    )
    print(
        f"Effective CM (perfect review): {fp['confusion_matrix_effective_perfect_review']} | "
        f"Auto-only CM: {fp['confusion_matrix_auto_decisions_only']}",
        flush=True,
    )

    print("\n--- Honest 5-Fold Cross-Validated Policy Cost ---")
    print(
        f"Pooled CV Cost/App : {cvp['pooled_per_applicant_cost']:.6f} "
        f"(fold mean={cvp['fold_cost_mean']:.6f} +/- {cvp['fold_cost_std']:.6f}, "
        f"range=[{cvp['fold_cost_min']:.6f}, {cvp['fold_cost_max']:.6f}])",
        flush=True,
    )
    for fr in cvp["fold_metrics"]:  # type: ignore[index]
        print(
            f"  Fold {fr['fold']}: t=[{fr['t_low']:.4f}, {fr['t_high']:.4f}) | "
            f"cost/app={fr['val_per_applicant_cost']:.6f} | rev_share={fr['val_review_share']:.2%}",
            flush=True,
        )

    print("\n--- Baselines Comparison ---")
    print(f"  Approve everyone                 : {bl['approve_everyone']['per_applicant_cost']:.6f}")
    print(f"  Reject everyone                  : {bl['reject_everyone']['per_applicant_cost']:.6f}")
    print(
        f"  Single theoretical (p*={bl['single_theoretical_cutoff']['cutoff']:.4f}): "
        f"{bl['single_theoretical_cutoff']['per_applicant_cost']:.6f} "
        f"(reject={bl['single_theoretical_cutoff']['reject_share']:.2%})"
    )
    print(
        f"  Single empirical (cap=0, t={bl['single_empirical_cutoff_no_review']['cutoff']:.4f}): "
        f"{bl['single_empirical_cutoff_no_review']['per_applicant_cost']:.6f} "
        f"(CV={bl['single_empirical_cutoff_no_review']['cv_pooled_per_applicant_cost']:.6f})"
    )

    print("\n--- Sensitivity Analysis (C_FN/C_FP x Review Capacity) ---")
    for row in summary["sensitivity_table"]:  # type: ignore[index]
        print(
            f"  ratio={int(row['c_fn_over_c_fp']):2d}:1 | cap={row['review_capacity']:.0%} | "
            f"t=[{row['t_low']:.4f}, {row['t_high']:.4f}) | "
            f"cost={row['per_applicant_cost']:.5f} (CV={row['cv_per_applicant_cost']:.5f}) | "
            f"rev={row['review_share']:.2%}",
            flush=True,
        )

    print(f"\nSaved artifacts : {args.thresholds_out}, {args.sensitivity_csv_out}, {args.cost_plot_out}, {args.zones_plot_out}, {args.sensitivity_plot_out}", flush=True)
    print(f"Runtime / RSS   : {summary['runtime_seconds']:.2f}s | {summary['peak_rss_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
