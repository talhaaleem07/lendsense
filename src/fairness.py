"""Day 12 Responsible-AI Fairness & Proxy Audit for LendSense.

Measures and reports subgroup performance, calibration, error rates, and
proxy predictability strictly on training out-of-fold predictions
(models/oof_xgb_calibrated.npy, models/oof_xgb_tuned.npy) and frozen
Day 10 thresholds (models/policy_thresholds.json).

Hard guarantees:
- Held-out test files (data/test.parquet, data/features_test.parquet) are
  strictly off limits and rejected by path validation.
- No retraining, retuning, or threshold changes of the official model.
- No raw applicant rows or SK_ID_CURR identifiers in any output; groups with
  fewer than MIN_GROUP_SIZE=1,000 applicants are flagged "too small to read"
  and their detailed rates are suppressed.
- Reproducible SEED=42 throughout stratified bootstraps and proxy models.

Usage:
    python -m src.fairness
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
import pyarrow.parquet as pq
import xgboost as xgb
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.calibration import (
    DEFAULT_CALIBRATED_OOF_OUT_PATH,
    DEFAULT_RAW_OOF_PATH,
    compute_ece_equal_width,
)
from src.features import DEFAULT_FEATURES_TRAIN_PATH, DROP_COLS, _get_peak_rss_mb
from src.policy import (
    DEFAULT_COST_CONFIG,
    DEFAULT_POLICY_THRESHOLDS_PATH,
    apply_policy,
    load_policy_thresholds,
)
from src.xgb_cv import (
    DEFAULT_CATEGORIES_OUT_PATH,
    DEFAULT_FOLDS_PATH,
    SEED,
    apply_categories,
    load_categories,
    load_train_X_y,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MIN_GROUP_SIZE = 1000
N_BOOTSTRAP = 1000
CALIBRATION_N_BINS = 5
ECE_N_BINS = 10

ALLOWED_DATA_FILENAMES = frozenset({"features_train.parquet"})
DEFAULT_TRAIN_ONLY_PATHS = (DEFAULT_FEATURES_TRAIN_PATH,)

AUDIT_SENSITIVE_COLS: tuple[str, ...] = (
    "TARGET",
    "CODE_GENDER",
    "DAYS_BIRTH",
    "NAME_FAMILY_STATUS",
    "NAME_EDUCATION_TYPE",
    "CNT_CHILDREN",
)

GENDER_ORDER: tuple[str, ...] = ("F", "M")
AGE_BAND_ORDER: tuple[str, ...] = (
    "under 30",
    "30-39",
    "40-49",
    "50-59",
    "60 and over",
)
CHILDREN_ORDER: tuple[str, ...] = ("no_children", "has_children")

DEFAULT_FAIRNESS_SUMMARY_JSON = PROJECT_ROOT / "models" / "fairness_summary.json"
DEFAULT_FAIRNESS_REPORT_MD = PROJECT_ROOT / "reports" / "fairness_report.md"

DEFAULT_PLOT_ZONES = PROJECT_ROOT / "reports" / "50_zone_shares_by_gender_age.png"
DEFAULT_PLOT_ERRORS = PROJECT_ROOT / "reports" / "51_error_rates_by_group.png"
DEFAULT_PLOT_CAL = PROJECT_ROOT / "reports" / "52_calibration_by_group.png"
DEFAULT_PLOT_GAPS = PROJECT_ROOT / "reports" / "53_gap_summary.png"
DEFAULT_PLOT_PROXY = PROJECT_ROOT / "reports" / "54_proxy_auc.png"

PROXY_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.1,
    "tree_method": "hist",
    "enable_categorical": True,
    "eval_metric": "auc",
    "random_state": SEED,
}


def validate_train_only_path(
    path: Path | str,
    *,
    allowed_filenames: frozenset[str] = ALLOWED_DATA_FILENAMES,
) -> Path:
    """Enforce that data-loading functions never open any test parquet or disallowed dataset."""
    p = Path(path)
    name_lower = p.name.lower()
    if "test" in name_lower:
        raise PermissionError(
            f"Refusing to open held-out/test path in fairness audit: {p}"
        )
    if p.name not in allowed_filenames:
        raise PermissionError(
            f"Path {p} is outside ALLOWED_DATA_FILENAMES={sorted(allowed_filenames)}"
        )
    return p


def load_audit_columns(
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    *,
    columns: tuple[str, ...] = AUDIT_SENSITIVE_COLS,
) -> pd.DataFrame:
    """Read strictly the needed aggregate/sensitive columns from features_train.parquet."""
    safe_path = validate_train_only_path(features_train_path)
    table = pq.read_table(safe_path, columns=list(columns))
    return table.to_pandas()


def load_proxy_dataset(
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    categories_path: Path = DEFAULT_CATEGORIES_OUT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load model-input 205 features (X) separately from sensitive labels (CODE_GENDER, DAYS_BIRTH)."""
    safe_path = validate_train_only_path(features_train_path)
    sens_table = pq.read_table(safe_path, columns=["CODE_GENDER", "DAYS_BIRTH"])
    sens_df = sens_table.to_pandas()

    X, _, num_cols, cat_cols = load_train_X_y(safe_path)
    categories_map = load_categories(categories_path)
    apply_categories(X, categories_map, inplace=True)

    # Confirm sensitive & identifier columns are completely absent from proxy features X
    leaked = [col for col in DROP_COLS if col in X.columns]
    if leaked:
        raise AssertionError(f"DROP_COLS leaked into proxy feature matrix X: {leaked}")
    if "TARGET" in X.columns:
        raise AssertionError("TARGET leaked into proxy feature matrix X.")
    return X, sens_df


def assign_age_band(age_years: np.ndarray | pd.Series) -> pd.Series:
    """Map continuous age in years to canonical 5 Day-12 age bands."""
    arr = np.asarray(age_years, dtype=np.float64)
    labels = np.full(len(arr), "missing", dtype=object)
    valid = np.isfinite(arr) & (arr >= 0.0)
    labels[valid & (arr < 30.0)] = "under 30"
    labels[valid & (arr >= 30.0) & (arr < 40.0)] = "30-39"
    labels[valid & (arr >= 40.0) & (arr < 50.0)] = "40-49"
    labels[valid & (arr >= 50.0) & (arr < 60.0)] = "50-59"
    labels[valid & (arr >= 60.0)] = "60 and over"
    return pd.Series(labels, dtype="object")


def _fast_binned_roc_pr_auc(
    pos_counts_desc: np.ndarray,
    neg_counts_desc: np.ndarray,
) -> tuple[float, float]:
    """Exact tie-aware ROC-AUC and PR-AUC from score-descending bin counts."""
    total_pos = int(pos_counts_desc.sum())
    total_neg = int(neg_counts_desc.sum())
    if total_pos == 0 or total_neg == 0:
        return float("nan"), float("nan")

    nonzero = (pos_counts_desc > 0) | (neg_counts_desc > 0)
    p_cnt = pos_counts_desc[nonzero].astype(np.float64)
    n_cnt = neg_counts_desc[nonzero].astype(np.float64)
    tot_cnt = p_cnt + n_cnt

    # Average ranks when descending (negatives before positives for ascending score AUC)
    # Reverse to ascending order for standard Mann-Whitney rank sum
    p_asc = p_cnt[::-1]
    n_asc = n_cnt[::-1]
    t_asc = tot_cnt[::-1]
    cum_t = np.cumsum(t_asc)
    starts = cum_t - t_asc
    avg_ranks = starts + (t_asc + 1.0) / 2.0
    pos_rank_sum = float(np.sum(p_asc * avg_ranks))
    roc_auc = (pos_rank_sum - total_pos * (total_pos + 1.0) / 2.0) / (total_pos * total_neg)

    # Exact average precision (sklearn tie step formulation)
    tp_cum = np.cumsum(p_cnt)
    tot_cum = np.cumsum(tot_cnt)
    prec = tp_cum / tot_cum
    pr_auc = float(np.sum((p_cnt / total_pos) * prec))
    return float(roc_auc), float(pr_auc)


def _compute_within_group_calibration(
    y_g: np.ndarray,
    p_cal_g: np.ndarray,
    *,
    n_bins: int = CALIBRATION_N_BINS,
    ece_bins: int = ECE_N_BINS,
) -> dict[str, Any]:
    """Compute equal-width ECE (10 bins) and quantile reliability bins (5 bins)."""
    ece_ew, _ = compute_ece_equal_width(y_g, p_cal_g, n_bins=ece_bins)
    n_g = len(y_g)
    q_eff = min(n_bins, max(1, n_g))
    ranks = pd.Series(p_cal_g).rank(method="first")
    bins = pd.qcut(ranks, q=q_eff, labels=False) + 1
    df_tmp = (
        pd.DataFrame({"bin": bins, "pred": p_cal_g, "y": y_g})
        .groupby("bin", sort=True)
        .agg(n=("y", "size"), defaults=("y", "sum"), mean_pred=("pred", "mean"), actual_rate=("y", "mean"))
        .reset_index()
    )
    df_tmp["diff_pp"] = (df_tmp["actual_rate"] - df_tmp["mean_pred"]) * 100.0
    ece_ef = float(np.sum((df_tmp["n"] / n_g) * np.abs(df_tmp["actual_rate"] - df_tmp["mean_pred"])))
    max_bin_err = float(np.max(np.abs(df_tmp["actual_rate"] - df_tmp["mean_pred"])))

    rows = [
        {
            "bin": int(r["bin"]),
            "n": int(r["n"]),
            "defaults": int(r["defaults"]),
            "mean_pred": float(r["mean_pred"]),
            "actual_rate": float(r["actual_rate"]),
            "diff_pp": float(r["diff_pp"]),
        }
        for _, r in df_tmp.iterrows()
    ]
    return {
        "n_quantile_bins": int(q_eff),
        "ece_equal_width_10bin": float(ece_ew),
        "ece_equal_freq_5bin": ece_ef,
        "max_bin_error": max_bin_err,
        "bins": rows,
    }


def _point_metrics_from_arrays(
    y_g: np.ndarray,
    p_cal_g: np.ndarray,
    p_raw_g: np.ndarray | None,
    dec_g: np.ndarray,
    cost_cfg: dict[str, float],
) -> dict[str, float | None]:
    n_g = len(y_g)
    c_fn = float(cost_cfg["C_FN"])
    c_fp = float(cost_cfg["C_FP"])
    c_rev = float(cost_cfg["C_REVIEW"])

    is_pos = y_g == 1
    is_neg = y_g == 0
    is_app = dec_g == "approve"
    is_rev = dec_g == "review"
    is_rej = dec_g == "reject"
    not_app = ~is_app

    n_pos = int(is_pos.sum())
    n_neg = int(is_neg.sum())
    n_app = int(is_app.sum())
    n_rev = int(is_rev.sum())
    n_rej = int(is_rej.sum())
    n_flagged = n_rev + n_rej

    app_pos = int(np.sum(is_app & is_pos))
    rev_pos = int(np.sum(is_rev & is_pos))
    rej_pos = int(np.sum(is_rej & is_pos))
    not_app_pos = rev_pos + rej_pos

    not_app_neg = int(np.sum(not_app & is_neg))
    rej_neg = int(np.sum(is_rej & is_neg))

    roc_cal = float(roc_auc_score(y_g, p_cal_g)) if (n_pos > 0 and n_neg > 0) else None
    pr_cal = float(average_precision_score(y_g, p_cal_g)) if n_pos > 0 else None
    roc_raw = (
        float(roc_auc_score(y_g, p_raw_g))
        if (p_raw_g is not None and n_pos > 0 and n_neg > 0)
        else None
    )
    pr_raw = (
        float(average_precision_score(y_g, p_raw_g))
        if (p_raw_g is not None and n_pos > 0)
        else None
    )

    total_cost = (c_fn * app_pos) + (c_rev * n_rev) + (c_fp * rej_neg)
    return {
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "default_rate": float(n_pos / n_g),
        "mean_pred_cal": float(p_cal_g.mean()),
        "mean_pred_raw": float(p_raw_g.mean()) if p_raw_g is not None else None,
        "cal_in_the_large_diff_pp": float((n_pos / n_g - float(p_cal_g.mean())) * 100.0),
        "approval_rate": float(n_app / n_g),
        "review_rate": float(n_rev / n_g),
        "reject_rate": float(n_rej / n_g),
        "not_auto_approved_rate": float(n_flagged / n_g),
        "not_auto_approved_among_neg": float(not_app_neg / n_neg) if n_neg > 0 else None,
        "rejected_among_neg": float(rej_neg / n_neg) if n_neg > 0 else None,
        "auto_approved_among_pos": float(app_pos / n_pos) if n_pos > 0 else None,
        "caught_among_pos": float(not_app_pos / n_pos) if n_pos > 0 else None,
        "reject_precision": float(rej_pos / n_rej) if n_rej > 0 else None,
        "review_precision": float(rev_pos / n_rev) if n_rev > 0 else None,
        "flagged_precision": float(not_app_pos / n_flagged) if n_flagged > 0 else None,
        "roc_auc": roc_cal,
        "pr_auc": pr_cal,
        "roc_auc_raw": roc_raw,
        "pr_auc_raw": pr_raw,
        "policy_cost_per_app": float(total_cost / n_g),
    }


def _summarize_ci(arr: np.ndarray) -> dict[str, float | None]:
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {"mean": None, "std": None, "ci_95_low": None, "ci_95_high": None}
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {
        "mean": float(finite.mean()),
        "std": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
        "ci_95_low": float(lo),
        "ci_95_high": float(hi),
    }


def _bootstrap_group_metrics(
    y_g: np.ndarray,
    p_cal_g: np.ndarray,
    dec_g: np.ndarray,
    cost_cfg: dict[str, float],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[dict[str, dict[str, float | None]], dict[str, np.ndarray]]:
    """Run exact subgroup-stratified bootstrap (fixes group size n_g, SEED=42)."""
    n_g = len(y_g)
    c_fn = float(cost_cfg["C_FN"])
    c_fp = float(cost_cfg["C_FP"])
    c_rev = float(cost_cfg["C_REVIEW"])

    # Encode decision x class into 6 integers: zone(0=app,1=rev,2=rej)*2 + y(0/1)
    zone_code = np.where(dec_g == "approve", 0, np.where(dec_g == "review", 1, 2)).astype(np.int64)
    state_code = zone_code * 2 + y_g.astype(np.int64)

    # Pre-bin p_cal descending for O(U) exact ROC-AUC / PR-AUC per bootstrap replicate
    u_desc = np.unique(p_cal_g)[::-1]
    u_asc = u_desc[::-1]
    bin_asc = np.searchsorted(u_asc, p_cal_g, side="left")
    bin_desc = (len(u_desc) - 1) - bin_asc
    n_u = len(u_desc)

    rng = np.random.default_rng(seed)
    boot_vecs: dict[str, np.ndarray] = {
        k: np.full(n_bootstrap, np.nan, dtype=np.float64)
        for k in (
            "default_rate",
            "mean_pred_cal",
            "approval_rate",
            "review_rate",
            "reject_rate",
            "not_auto_approved_among_neg",
            "rejected_among_neg",
            "auto_approved_among_pos",
            "caught_among_pos",
            "reject_precision",
            "review_precision",
            "roc_auc",
            "pr_auc",
            "policy_cost_per_app",
        )
    }

    is_pos = y_g == 1
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_g, size=n_g)
        sc = state_code[idx]
        counts = np.bincount(sc, minlength=6)
        neg_app, pos_app, neg_rev, pos_rev, neg_rej, pos_rej = (int(counts[i]) for i in range(6))

        n_pos = pos_app + pos_rev + pos_rej
        n_neg = neg_app + neg_rev + neg_rej
        n_app = neg_app + pos_app
        n_rev = neg_rev + pos_rev
        n_rej = neg_rej + pos_rej

        boot_vecs["default_rate"][b] = n_pos / n_g
        boot_vecs["mean_pred_cal"][b] = float(p_cal_g[idx].mean())
        boot_vecs["approval_rate"][b] = n_app / n_g
        boot_vecs["review_rate"][b] = n_rev / n_g
        boot_vecs["reject_rate"][b] = n_rej / n_g
        if n_neg > 0:
            boot_vecs["not_auto_approved_among_neg"][b] = (neg_rev + neg_rej) / n_neg
            boot_vecs["rejected_among_neg"][b] = neg_rej / n_neg
        if n_pos > 0:
            boot_vecs["auto_approved_among_pos"][b] = pos_app / n_pos
            boot_vecs["caught_among_pos"][b] = (pos_rev + pos_rej) / n_pos
        if n_rej > 0:
            boot_vecs["reject_precision"][b] = pos_rej / n_rej
        if n_rev > 0:
            boot_vecs["review_precision"][b] = pos_rev / n_rev

        tot_cost = (c_fn * pos_app) + (c_rev * n_rev) + (c_fp * neg_rej)
        boot_vecs["policy_cost_per_app"][b] = tot_cost / n_g

        b_bins = bin_desc[idx]
        b_pos_mask = is_pos[idx]
        pos_hist = np.bincount(b_bins[b_pos_mask], minlength=n_u)
        neg_hist = np.bincount(b_bins[~b_pos_mask], minlength=n_u)
        roc_b, pr_b = _fast_binned_roc_pr_auc(pos_hist, neg_hist)
        boot_vecs["roc_auc"][b] = roc_b
        boot_vecs["pr_auc"][b] = pr_b

    cis = {key: _summarize_ci(vec) for key, vec in boot_vecs.items()}
    return cis, boot_vecs


def compute_group_metrics(
    y_true: np.ndarray,
    p_cal: np.ndarray,
    decisions: np.ndarray,
    group_labels: pd.Series | np.ndarray,
    *,
    p_raw: np.ndarray | None = None,
    group_order: tuple[str, ...] | list[str] | None = None,
    cost_config: dict[str, float] | None = None,
    min_group_size: int = MIN_GROUP_SIZE,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Compute point estimates, calibration, and stratified bootstrap 95% CIs per subgroup."""
    cfg = dict(DEFAULT_COST_CONFIG)
    if cost_config:
        cfg.update(cost_config)

    y_arr = np.asarray(y_true, dtype=np.int64)
    cal_arr = np.asarray(p_cal, dtype=np.float64)
    raw_arr = np.asarray(p_raw, dtype=np.float64) if p_raw is not None else None
    dec_arr = np.asarray(decisions)
    grp_series = pd.Series(group_labels)

    valid_mask = grp_series.notna() & (grp_series.astype(str) != "missing")
    present_names = [str(v) for v in grp_series[valid_mask].unique().tolist()]

    if group_order is not None:
        ordered_names = [g for g in group_order if g in present_names]
        ordered_names.extend(sorted(g for g in present_names if g not in set(ordered_names)))
    else:
        counts_map = grp_series[valid_mask].astype(str).value_counts().to_dict()
        ordered_names = sorted(present_names, key=lambda g: (-int(counts_map[g]), g))

    results: dict[str, dict[str, Any]] = {}
    boot_arrays: dict[str, dict[str, np.ndarray]] = {}

    for g_idx, g_name in enumerate(ordered_names):
        mask = (grp_series.astype(str) == g_name) & valid_mask
        mask_arr = mask.to_numpy(dtype=bool)
        n_g = int(mask_arr.sum())

        if n_g < int(min_group_size):
            results[g_name] = {
                "group": g_name,
                "n": n_g,
                "too_small_to_read": True,
                "status": f"too small to read (n < {min_group_size:,}; suppressed)",
                "metrics": None,
                "ci_95": None,
                "calibration": None,
            }
            continue

        y_g = y_arr[mask_arr]
        p_cal_g = cal_arr[mask_arr]
        p_raw_g = raw_arr[mask_arr] if raw_arr is not None else None
        dec_g = dec_arr[mask_arr]

        pt = _point_metrics_from_arrays(y_g, p_cal_g, p_raw_g, dec_g, cfg)
        cal_tbl = _compute_within_group_calibration(y_g, p_cal_g)
        cis, b_vecs = _bootstrap_group_metrics(
            y_g,
            p_cal_g,
            dec_g,
            cfg,
            n_bootstrap=n_bootstrap,
            seed=int(seed) + g_idx,
        )
        results[g_name] = {
            "group": g_name,
            "n": n_g,
            "too_small_to_read": False,
            "status": "ok",
            "metrics": pt,
            "ci_95": cis,
            "calibration": cal_tbl,
        }
        boot_arrays[g_name] = b_vecs

    return results, boot_arrays


def _diff_ci(vec_a: np.ndarray, vec_b: np.ndarray, *, scale: float = 1.0) -> dict[str, Any]:
    diff = (vec_a - vec_b) * scale
    finite = diff[np.isfinite(diff)]
    if len(finite) == 0:
        return {"mean": None, "ci_95_low": None, "ci_95_high": None, "excludes_zero": False}
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {
        "mean": float(finite.mean()),
        "ci_95_low": float(lo),
        "ci_95_high": float(hi),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _ratio_ci(num_vec: np.ndarray, den_vec: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(num_vec) & np.isfinite(den_vec) & (den_vec > 0.0)
    if not np.any(valid):
        return {"mean": None, "ci_95_low": None, "ci_95_high": None, "excludes_one": False}
    ratio = num_vec[valid] / den_vec[valid]
    lo, hi = np.percentile(ratio, [2.5, 97.5])
    return {
        "mean": float(ratio.mean()),
        "ci_95_low": float(lo),
        "ci_95_high": float(hi),
        "excludes_one": bool(lo > 1.0 or hi < 1.0),
    }


def compute_gap_summaries(
    group_results: dict[str, dict[str, Any]],
    boot_arrays: dict[str, dict[str, np.ndarray]],
    *,
    reference_group: str | None = None,
) -> dict[str, Any]:
    """Compute disparities and bootstrap intervals vs. the largest valid group."""
    valid_names = [g for g, info in group_results.items() if not info["too_small_to_read"]]
    if not valid_names:
        return {
            "reference_group": None,
            "reference_n": 0,
            "comparisons": {},
            "max_min_ranges": {},
        }

    ref_name = (
        reference_group
        if (reference_group in valid_names)
        else max(valid_names, key=lambda g: int(group_results[g]["n"]))
    )
    ref_m = group_results[ref_name]["metrics"]
    ref_b = boot_arrays[ref_name]

    comparisons: dict[str, dict[str, Any]] = {}
    for g_name in valid_names:
        if g_name == ref_name:
            continue
        m = group_results[g_name]["metrics"]
        b = boot_arrays[g_name]

        dir_pt = (
            float(m["approval_rate"] / ref_m["approval_rate"])
            if ref_m["approval_rate"] and ref_m["approval_rate"] > 0
            else None
        )
        dp_pp = float((m["approval_rate"] - ref_m["approval_rate"]) * 100.0)
        eopp_pp = (
            float((m["caught_among_pos"] - ref_m["caught_among_pos"]) * 100.0)
            if (m["caught_among_pos"] is not None and ref_m["caught_among_pos"] is not None)
            else None
        )
        blocked_pp = (
            float((m["not_auto_approved_among_neg"] - ref_m["not_auto_approved_among_neg"]) * 100.0)
            if (m["not_auto_approved_among_neg"] is not None and ref_m["not_auto_approved_among_neg"] is not None)
            else None
        )
        rej_neg_pp = (
            float((m["rejected_among_neg"] - ref_m["rejected_among_neg"]) * 100.0)
            if (m["rejected_among_neg"] is not None and ref_m["rejected_among_neg"] is not None)
            else None
        )
        cost_gap = float(m["policy_cost_per_app"] - ref_m["policy_cost_per_app"])
        roc_gap = (
            float(m["roc_auc"] - ref_m["roc_auc"])
            if (m["roc_auc"] is not None and ref_m["roc_auc"] is not None)
            else None
        )

        eq_odds_max = max(
            abs(eopp_pp) if eopp_pp is not None else 0.0,
            abs(blocked_pp) if blocked_pp is not None else 0.0,
        )

        comparisons[g_name] = {
            "group": g_name,
            "n": int(group_results[g_name]["n"]),
            "disparate_impact_ratio": {
                "point": dir_pt,
                **_ratio_ci(b["approval_rate"], ref_b["approval_rate"]),
            },
            "demographic_parity_diff_pp": {
                "point": dp_pp,
                **_diff_ci(b["approval_rate"], ref_b["approval_rate"], scale=100.0),
            },
            "equal_opportunity_recall_gap_pp": {
                "point": eopp_pp,
                **_diff_ci(b["caught_among_pos"], ref_b["caught_among_pos"], scale=100.0),
            },
            "blocked_good_customers_gap_pp": {
                "point": blocked_pp,
                **_diff_ci(b["not_auto_approved_among_neg"], ref_b["not_auto_approved_among_neg"], scale=100.0),
            },
            "rejected_good_customers_gap_pp": {
                "point": rej_neg_pp,
                **_diff_ci(b["rejected_among_neg"], ref_b["rejected_among_neg"], scale=100.0),
            },
            "equalized_odds_max_gap_pp": float(eq_odds_max),
            "policy_cost_gap_per_app": {
                "point": cost_gap,
                **_diff_ci(b["policy_cost_per_app"], ref_b["policy_cost_per_app"], scale=1.0),
            },
            "roc_auc_gap": {
                "point": roc_gap,
                **_diff_ci(b["roc_auc"], ref_b["roc_auc"], scale=1.0),
            },
        }

    # Max-min ranges across all valid groups in this grouping variable
    ranges: dict[str, dict[str, Any]] = {}
    range_specs = [
        ("default_rate_pp", "default_rate", 100.0),
        ("approval_rate_pp", "approval_rate", 100.0),
        ("review_rate_pp", "review_rate", 100.0),
        ("reject_rate_pp", "reject_rate", 100.0),
        ("not_auto_approved_among_neg_pp", "not_auto_approved_among_neg", 100.0),
        ("rejected_among_neg_pp", "rejected_among_neg", 100.0),
        ("caught_among_pos_pp", "caught_among_pos", 100.0),
        ("roc_auc", "roc_auc", 1.0),
        ("pr_auc", "pr_auc", 1.0),
        ("policy_cost_per_app", "policy_cost_per_app", 1.0),
    ]
    for out_key, metric_key, scale in range_specs:
        vals = [
            (g, float(group_results[g]["metrics"][metric_key]) * scale)
            for g in valid_names
            if group_results[g]["metrics"][metric_key] is not None
        ]
        if vals:
            min_g, min_v = min(vals, key=lambda kv: kv[1])
            max_g, max_v = max(vals, key=lambda kv: kv[1])
            ranges[out_key] = {
                "min_group": min_g,
                "min_val": min_v,
                "max_group": max_g,
                "max_val": max_v,
                "spread": float(max_v - min_v),
            }

    return {
        "reference_group": ref_name,
        "reference_n": int(group_results[ref_name]["n"]),
        "comparisons": comparisons,
        "max_min_ranges": ranges,
    }


def _fit_proxy_cv(
    X: pd.DataFrame,
    y_bin: np.ndarray,
    *,
    task_name: str,
    n_splits: int = 3,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run fast 3-fold CV XGBoost predicting a dropped sensitive attribute from 205 inputs."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y_bin), np.nan, dtype=np.float64)
    feat_names = list(X.columns)
    gain_mat = np.zeros((n_splits, len(feat_names)), dtype=np.float64)
    fold_aucs: list[float] = []

    t0 = time.perf_counter()
    for f_idx, (tr_idx, val_idx) in enumerate(skf.split(X, y_bin)):
        clf = xgb.XGBClassifier(**PROXY_XGB_PARAMS)
        clf.fit(X.iloc[tr_idx], y_bin[tr_idx], verbose=False)
        val_p = clf.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = val_p
        auc = float(roc_auc_score(y_bin[val_idx], val_p))
        fold_aucs.append(auc)

        gain_map = clf.get_booster().get_score(importance_type="gain")
        raw_g = np.array(
            [float(gain_map.get(col, gain_map.get(f"f{i}", 0.0))) for i, col in enumerate(feat_names)],
            dtype=np.float64,
        )
        g_sum = float(raw_g.sum())
        gain_mat[f_idx] = raw_g / g_sum if g_sum > 0 else 0.0
        del clf
        gc.collect()

    oof_auc = float(roc_auc_score(y_bin, oof))
    mean_gain_share = gain_mat.mean(axis=0)
    top_idx = np.argsort(-mean_gain_share, kind="mergesort")[:10]
    top_10 = [
        {"feature": feat_names[int(i)], "gain_share": float(mean_gain_share[int(i)])}
        for i in top_idx
    ]
    return {
        "task": task_name,
        "n_rows": int(len(y_bin)),
        "positive_rate": float(y_bin.mean()),
        "oof_roc_auc": oof_auc,
        "cv_roc_auc_mean": float(np.mean(fold_aucs)),
        "cv_roc_auc_std": float(np.std(fold_aucs, ddof=1)),
        "fold_aucs": fold_aucs,
        "top_10_gain_features": top_10,
        "runtime_seconds": round(float(time.perf_counter() - t0), 2),
    }


def run_proxy_study(
    features_train_path: Path,
    categories_path: Path,
    p_cal: np.ndarray,
    p_raw: np.ndarray,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    """Predict excluded gender and under-30 from 205 inputs and measure Spearman correlations."""
    print("Running proxy study (predicting excluded gender and under-30 from 205 model inputs)...", flush=True)
    X, sens_df = load_proxy_dataset(features_train_path, categories_path)

    # Spearman correlations between official OOF score and excluded attributes
    age_years = -sens_df["DAYS_BIRTH"].to_numpy(dtype=np.float64) / 365.25
    under30_bin = (age_years < 30.0).astype(np.int64)
    gender_str = sens_df["CODE_GENDER"].astype("object")
    fm_mask = gender_str.isin(["F", "M"]).to_numpy(dtype=bool)
    gender_bin_fm = (gender_str[fm_mask] == "M").to_numpy(dtype=np.int64)

    sp_age_cal = spearmanr(p_cal, age_years)
    sp_age_raw = spearmanr(p_raw, age_years)
    sp_u30_cal = spearmanr(p_cal, under30_bin)
    sp_gen_cal = spearmanr(p_cal[fm_mask], gender_bin_fm)
    sp_gen_raw = spearmanr(p_raw[fm_mask], gender_bin_fm)

    # Task (a): predict gender M vs F (excluding 2 NaN gender rows)
    X_fm = X.iloc[np.flatnonzero(fm_mask)]
    proxy_gender = _fit_proxy_cv(
        X_fm,
        gender_bin_fm,
        task_name="predict_gender_M_vs_F",
        n_splits=3,
        seed=seed,
    )
    del X_fm
    gc.collect()

    # Task (b): predict age under 30 vs 30+ on all train rows
    proxy_under30 = _fit_proxy_cv(
        X,
        under30_bin,
        task_name="predict_age_under_30",
        n_splits=3,
        seed=seed,
    )
    del X, sens_df
    gc.collect()

    return {
        "params": dict(PROXY_XGB_PARAMS),
        "n_splits": 3,
        "gender_task": proxy_gender,
        "age_under30_task": proxy_under30,
        "spearman_correlations": {
            "cal_risk_vs_age_years": {"rho": float(sp_age_cal.statistic), "pvalue": float(sp_age_cal.pvalue)},
            "raw_risk_vs_age_years": {"rho": float(sp_age_raw.statistic), "pvalue": float(sp_age_raw.pvalue)},
            "cal_risk_vs_under30_1_0": {"rho": float(sp_u30_cal.statistic), "pvalue": float(sp_u30_cal.pvalue)},
            "cal_risk_vs_gender_M1_F0": {"rho": float(sp_gen_cal.statistic), "pvalue": float(sp_gen_cal.pvalue)},
            "raw_risk_vs_gender_M1_F0": {"rho": float(sp_gen_raw.statistic), "pvalue": float(sp_gen_raw.pvalue)},
        },
        "peak_rss_mb": _get_peak_rss_mb(),
    }


def _plot_zone_shares(
    gender_res: dict[str, dict[str, Any]],
    age_res: dict[str, dict[str, Any]],
    out_path: Path = DEFAULT_PLOT_ZONES,
) -> Path:
    rows: list[tuple[str, float, float, float, int]] = []
    for g in GENDER_ORDER:
        if g in gender_res and not gender_res[g]["too_small_to_read"]:
            m = gender_res[g]["metrics"]
            rows.append((f"Gender: {g}", m["approval_rate"] * 100, m["review_rate"] * 100, m["reject_rate"] * 100, gender_res[g]["n"]))
    for a in AGE_BAND_ORDER:
        if a in age_res and not age_res[a]["too_small_to_read"]:
            m = age_res[a]["metrics"]
            rows.append((f"Age: {a}", m["approval_rate"] * 100, m["review_rate"] * 100, m["reject_rate"] * 100, age_res[a]["n"]))

    labels = [f"{r[0]} (n={r[4]:,})" for r in rows]
    app = np.array([r[1] for r in rows])
    rev = np.array([r[2] for r in rows])
    rej = np.array([r[3] for r in rows])

    y_pos = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(11.2, 5.8), facecolor="white")
    ax.barh(y_pos, app, color="#2ca02c", alpha=0.82, label="Approve (< 0.1320)")
    ax.barh(y_pos, rev, left=app, color="#ff9f1c", alpha=0.85, label="Manual Review [0.1320, 0.2902)")
    ax.barh(y_pos, rej, left=app + rev, color="#d62728", alpha=0.85, label="Reject (>= 0.2902)")

    for yp, a_v, r_v, j_v in zip(y_pos, app, rev, rej):
        ax.text(a_v / 2.0, yp, f"{a_v:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=8.5)
        ax.text(a_v + r_v / 2.0, yp, f"{r_v:.1f}%", va="center", ha="center", color="#222222", fontweight="bold", fontsize=8.5)
        if j_v >= 2.8:
            ax.text(a_v + r_v + j_v / 2.0, yp, f"{j_v:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=8.0)
        else:
            ax.text(100.8, yp, f"{j_v:.1f}%", va="center", ha="left", color="#922b21", fontweight="bold", fontsize=8.0)

    ax.axhline(len(AGE_BAND_ORDER) - 0.5, color="#333333", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0.0, 106.5)
    ax.set_xlabel("Share of Applicants (%)", fontsize=10, fontweight="bold")
    ax.set_title("Frozen Day 10 Policy Decision Shares by Gender and Age Band (OOF)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=True, fontsize=9.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_error_rates(
    gender_res: dict[str, dict[str, Any]],
    age_res: dict[str, dict[str, Any]],
    out_path: Path = DEFAULT_PLOT_ERRORS,
) -> Path:
    items = [
        *[("Gender: " + g, gender_res[g]) for g in GENDER_ORDER if g in gender_res and not gender_res[g]["too_small_to_read"]],
        *[("Age: " + a, age_res[a]) for a in AGE_BAND_ORDER if a in age_res and not age_res[a]["too_small_to_read"]],
    ]
    labels = [x[0] for x in items]
    x_pos = np.arange(len(labels))

    blk_pt = [x[1]["metrics"]["not_auto_approved_among_neg"] * 100 for x in items]
    blk_lo = [blk_pt[i] - items[i][1]["ci_95"]["not_auto_approved_among_neg"]["ci_95_low"] * 100 for i in range(len(items))]
    blk_hi = [items[i][1]["ci_95"]["not_auto_approved_among_neg"]["ci_95_high"] * 100 - blk_pt[i] for i in range(len(items))]

    rej_neg_pt = [x[1]["metrics"]["rejected_among_neg"] * 100 for x in items]

    rec_pt = [x[1]["metrics"]["caught_among_pos"] * 100 for x in items]
    rec_lo = [rec_pt[i] - items[i][1]["ci_95"]["caught_among_pos"]["ci_95_low"] * 100 for i in range(len(items))]
    rec_hi = [items[i][1]["ci_95"]["caught_among_pos"]["ci_95_high"] * 100 - rec_pt[i] for i in range(len(items))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), facecolor="white")
    ax1.errorbar(x_pos, blk_pt, yerr=[blk_lo, blk_hi], fmt="o-", color="#d95f02", capsize=4, linewidth=2.0, label="Not Auto-Approved (Review+Reject | Repaid)")
    ax1.plot(x_pos, rej_neg_pt, "s--", color="#7570b3", linewidth=1.6, label="Outright Rejected (Reject | Repaid)")
    ax1.axvline(len(GENDER_ORDER) - 0.5, color="#555555", linestyle=":", linewidth=1.1)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.8)
    ax1.set_ylabel("Rate Among Repayers (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Good Customers Blocked / Reviewed (TARGET = 0)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8.5, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.errorbar(x_pos, rec_pt, yerr=[rec_lo, rec_hi], fmt="o-", color="#1b9e77", capsize=4, linewidth=2.0, label="Defaulters Caught (Review+Reject | Defaulted)")
    ax2.axvline(len(GENDER_ORDER) - 0.5, color="#555555", linestyle=":", linewidth=1.1)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.8)
    ax2.set_ylabel("Recall Among Defaulters (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Defaulters Caught Rate (TARGET = 1)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="best", fontsize=8.5, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_calibration_by_group(
    gender_res: dict[str, dict[str, Any]],
    age_res: dict[str, dict[str, Any]],
    out_path: Path = DEFAULT_PLOT_CAL,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), facecolor="white")

    max_xy = 0.25
    for g, col in [("F", "#1f77b4"), ("M", "#d62728")]:
        if g in gender_res and not gender_res[g]["too_small_to_read"]:
            bins = pd.DataFrame(gender_res[g]["calibration"]["bins"])
            ece = gender_res[g]["calibration"]["ece_equal_width_10bin"]
            ax1.plot(bins["mean_pred"], bins["actual_rate"], "o-", color=col, linewidth=2.0, label=f"{g} (ECE_ew={ece:.4f})")
            max_xy = max(max_xy, float(bins["mean_pred"].max()), float(bins["actual_rate"].max()))
    ax1.plot([0, max_xy * 1.08], [0, max_xy * 1.08], "--", color="#333333", linewidth=1.2, label="Perfect Calibration")
    ax1.set_title("Within-Group Calibration: Gender (5 Quantile Bins)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Mean Calibrated Predicted Risk", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Observed Default Rate", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    age_palette = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3"]
    max_a = 0.25
    for a, col in zip(AGE_BAND_ORDER, age_palette):
        if a in age_res and not age_res[a]["too_small_to_read"]:
            bins = pd.DataFrame(age_res[a]["calibration"]["bins"])
            ece = age_res[a]["calibration"]["ece_equal_width_10bin"]
            ax2.plot(bins["mean_pred"], bins["actual_rate"], "s-", color=col, linewidth=1.8, label=f"{a} (ECE_ew={ece:.4f})")
            max_a = max(max_a, float(bins["mean_pred"].max()), float(bins["actual_rate"].max()))
    ax2.plot([0, max_a * 1.08], [0, max_a * 1.08], "--", color="#333333", linewidth=1.2, label="Perfect Calibration")
    ax2.set_title("Within-Group Calibration: Age Bands (5 Quantile Bins)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Mean Calibrated Predicted Risk", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Observed Default Rate", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_gap_summary(
    gender_gaps: dict[str, Any],
    age_gaps: dict[str, Any],
    out_path: Path = DEFAULT_PLOT_GAPS,
) -> Path:
    entries: list[tuple[str, float, float, float, str]] = []
    for attr_label, gap_dict in [("Gender (vs F)", gender_gaps), (f"Age (vs {age_gaps['reference_group']})", age_gaps)]:
        for g_name, comp in gap_dict["comparisons"].items():
            for metric_label, key in [
                ("Approval Gap", "demographic_parity_diff_pp"),
                ("Blocked Good Gap", "blocked_good_customers_gap_pp"),
                ("Recall Gap", "equal_opportunity_recall_gap_pp"),
            ]:
                info = comp[key]
                entries.append((f"{attr_label} | {g_name}: {metric_label}", info["point"], info["ci_95_low"], info["ci_95_high"], metric_label))

    y_pos = np.arange(len(entries))[::-1]
    color_map = {"Approval Gap": "#1f77b4", "Blocked Good Gap": "#d95f02", "Recall Gap": "#1b9e77"}

    fig, ax = plt.subplots(figsize=(11.5, max(5.2, 0.44 * len(entries))), facecolor="white")
    for yp, (lbl, pt, lo, hi, m_lbl) in zip(y_pos, entries):
        ax.errorbar(pt, yp, xerr=[[pt - lo], [hi - pt]], fmt="o", color=color_map[m_lbl], capsize=3.5, markersize=6, linewidth=1.8)

    ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in entries], fontsize=8.8)
    ax.set_xlabel("Gap vs. Reference Group (Percentage Points, 95% Bootstrap CI)", fontsize=10, fontweight="bold")
    ax.set_title("Subgroup Gaps Relative to Reference Group (OOF Policy & Calibrated Risk)", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_proxy_auc(proxy_summary: dict[str, Any], out_path: Path = DEFAULT_PLOT_PROXY) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 5.4), facecolor="white")

    g_auc = proxy_summary["gender_task"]["oof_roc_auc"]
    a_auc = proxy_summary["age_under30_task"]["oof_roc_auc"]
    bars = ax1.bar(["Gender\n(M vs F)", "Age Band\n(< 30 vs 30+)"], [g_auc, a_auc], color=["#2b7bba", "#ff7f0e"], width=0.55)
    ax1.axhline(0.50, linestyle="--", color="#555555", linewidth=1.3, label="Random (0.50)")
    for b, val in zip(bars, [g_auc, a_auc]):
        ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.012, f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax1.set_ylim(0.4, 1.0)
    ax1.set_ylabel("3-Fold OOF ROC-AUC", fontsize=10, fontweight="bold")
    ax1.set_title("Proxy Predictability (205 Inputs Only)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for ax, t_key, title, col in [
        (ax2, "gender_task", "Top 10 Proxies: Gender (Gain Share)", "#2b7bba"),
        (ax3, "age_under30_task", "Top 10 Proxies: Age < 30 (Gain Share)", "#ff7f0e"),
    ]:
        top = list(reversed(proxy_summary[t_key]["top_10_gain_features"]))
        y_pos = np.arange(len(top))
        vals = [r["gain_share"] * 100.0 for r in top]
        ax.barh(y_pos, vals, color=col, alpha=0.85, height=0.68)
        for yp, v in zip(y_pos, vals):
            ax.text(v + max(vals) * 0.02, yp, f"{v:.1f}%", va="center", ha="left", fontsize=8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["feature"] for r in top], fontsize=8.2)
        ax.set_xlim(0.0, max(vals) * 1.25)
        ax.set_xlabel("Mean Gain Share (%)", fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _fmt_pct_ci(pt: float | None, ci: dict[str, Any] | None) -> str:
    if pt is None or ci is None or ci.get("ci_95_low") is None:
        return "n/a"
    return f"{pt*100:.2f}% [{ci['ci_95_low']*100:.2f}%, {ci['ci_95_high']*100:.2f}%]"


def _fmt_pp_ci(info: dict[str, Any]) -> str:
    pt = info.get("point")
    lo = info.get("ci_95_low")
    hi = info.get("ci_95_high")
    if pt is None or lo is None or hi is None:
        return "n/a"
    sig = " *" if info.get("excludes_zero") else ""
    return f"{pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]{sig}"


def _build_group_table_md(res: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| Group | n | Default Rate [95% CI] | Mean Pred | Approve [95% CI] | Review | Reject | Good Blocked (Not Auto-App, y=0) | Good Rejected (y=0) | Defaulters Caught (Recall, y=1) | Reject Prec | Review Prec | ROC-AUC (Cal / Raw) | PR-AUC | ECE (EW) | Cost/App |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g_name, info in res.items():
        if info["too_small_to_read"]:
            lines.append(
                f"| `{g_name}` | {info['n']:,} | *too small to read (< 1,000)* | — | — | — | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        m = info["metrics"]
        ci = info["ci_95"]
        cal = info["calibration"]
        lines.append(
            f"| `{g_name}` | {info['n']:,} | {_fmt_pct_ci(m['default_rate'], ci['default_rate'])} | "
            f"{m['mean_pred_cal']*100:.2f}% | {_fmt_pct_ci(m['approval_rate'], ci['approval_rate'])} | "
            f"{m['review_rate']*100:.2f}% | {m['reject_rate']*100:.2f}% | "
            f"{_fmt_pct_ci(m['not_auto_approved_among_neg'], ci['not_auto_approved_among_neg'])} | "
            f"{_fmt_pct_ci(m['rejected_among_neg'], ci['rejected_among_neg'])} | "
            f"{_fmt_pct_ci(m['caught_among_pos'], ci['caught_among_pos'])} | "
            f"{m['reject_precision']*100:.2f}% | {m['review_precision']*100:.2f}% | "
            f"{m['roc_auc']:.4f} / {m['roc_auc_raw']:.4f} | {m['pr_auc']:.4f} | "
            f"{cal['ece_equal_width_10bin']:.4f} | {m['policy_cost_per_app']:.4f} |"
        )
    return lines


def _build_secondary_table_md(res: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| Group | n | Default Rate | Approve Rate | Review Rate | Reject Rate | Good Blocked (y=0) | Defaulters Caught (y=1) | ROC-AUC (Cal) | Cost/App |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g_name, info in res.items():
        if info["too_small_to_read"]:
            lines.append(f"| `{g_name}` | {info['n']:,} | *too small to read (< 1,000)* | — | — | — | — | — | — | — |")
            continue
        m = info["metrics"]
        lines.append(
            f"| `{g_name}` | {info['n']:,} | {m['default_rate']*100:.2f}% | "
            f"{m['approval_rate']*100:.2f}% | {m['review_rate']*100:.2f}% | {m['reject_rate']*100:.2f}% | "
            f"{m['not_auto_approved_among_neg']*100:.2f}% | {m['caught_among_pos']*100:.2f}% | "
            f"{m['roc_auc']:.4f} | {m['policy_cost_per_app']:.4f} |"
        )
    return lines


def _build_gap_table_md(gap_dict: dict[str, Any]) -> list[str]:
    lines = [
        f"Reference group: **`{gap_dict['reference_group']}`** (`n = {gap_dict['reference_n']:,}`). `*` indicates the 95% bootstrap interval excludes zero (`excludes_one` for DIR).",
        "",
        "| Group vs. Reference | Disparate Impact Ratio | Approval Gap (DP) | Blocked Good Gap (y=0) | Rejected Good Gap (y=0) | Defaulters Caught Gap (EOp) | Cost Gap / App |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g_name, c in gap_dict["comparisons"].items():
        dir_info = c["disparate_impact_ratio"]
        dir_star = " *" if dir_info.get("excludes_one") else ""
        dir_str = f"{dir_info['point']:.3f} [{dir_info['ci_95_low']:.3f}, {dir_info['ci_95_high']:.3f}]{dir_star}"
        cg = c["policy_cost_gap_per_app"]
        cg_star = " *" if cg.get("excludes_zero") else ""
        cg_str = f"{cg['point']:+.4f} [{cg['ci_95_low']:+.4f}, {cg['ci_95_high']:+.4f}]{cg_star}"
        lines.append(
            f"| `{g_name}` | {dir_str} | {_fmt_pp_ci(c['demographic_parity_diff_pp'])} | "
            f"{_fmt_pp_ci(c['blocked_good_customers_gap_pp'])} | {_fmt_pp_ci(c['rejected_good_customers_gap_pp'])} | "
            f"{_fmt_pp_ci(c['equal_opportunity_recall_gap_pp'])} | {cg_str} |"
        )
    return lines


def write_fairness_report(summary: dict[str, Any], out_path: Path = DEFAULT_FAIRNESS_REPORT_MD) -> Path:
    """Write the complete structured 9-section fairness report to reports/fairness_report.md."""
    g_res = summary["groups"]["gender"]
    a_res = summary["groups"]["age_band"]
    inter_res = summary["groups"]["gender_x_age_band"]
    edu_res = summary["groups"]["education_type"]
    fam_res = summary["groups"]["family_status"]
    child_res = summary["groups"]["has_children"]

    g_gap = summary["gaps"]["gender"]
    a_gap = summary["gaps"]["age_band"]
    proxy = summary["proxy_study"]
    sp = proxy["spearman_correlations"]

    m_comp = g_gap["comparisons"].get("M", {})
    m_dp = m_comp.get("demographic_parity_diff_pp", {}).get("point", 0.0)
    m_dir = m_comp.get("disparate_impact_ratio", {}).get("point", 1.0)
    m_blk = m_comp.get("blocked_good_customers_gap_pp", {}).get("point", 0.0)
    m_rec = m_comp.get("equal_opportunity_recall_gap_pp", {}).get("point", 0.0)

    a_app_rng = a_gap["max_min_ranges"].get("approval_rate_pp", {})
    a_def_rng = a_gap["max_min_ranges"].get("default_rate_pp", {})

    lines: list[str] = [
        "# LendSense — Day 12 Responsible-AI Fairness & Proxy Audit",
        "",
        f"**Audit Timestamp:** `{summary['audited_at']}` | **Sample Size:** `n = {summary['n_rows']:,}` (100% Training Out-of-Fold Only) | **Held-Out Test Used:** `False`",
        "",
        "## 1. Purpose and Honest Scope",
        "This report documents subgroup differences, calibration behavior, and proxy predictability across sensitive demographic attributes in the **LendSense** credit-risk prototype (built on the historical Home Credit Default Risk dataset). **This is a portfolio demonstration, not a deployed real-world lending system.** Although direct protected and proxy attributes (`CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `NAME_EDUCATION_TYPE`, `CNT_CHILDREN`, plus `SK_ID_CURR` and `TARGET`) were excluded (`DROP_COLS`) before fitting the official tuned XGBoost model, omitting columns alone does not prevent correlated features from reflecting group differences. This audit measures those differences and gaps honestly without altering the model, calibrator, or thresholds.",
        "",
        "## 2. Data and Method",
        f"- **Data Source & Leakage Isolation:** Strictly training out-of-fold predictions (`models/oof_xgb_calibrated.npy` and raw `models/oof_xgb_tuned.npy`, aligned row-for-row with `data/features_train.parquet`, `n = {summary['n_rows']:,}`), where every applicant's score was produced by a fold model trained without seeing that row. Held-out test files were never opened.",
        f"- **Frozen Policy Rules Audited (`models/policy_thresholds.json`):** `approve` if calibrated `p < {summary['thresholds']['t_low']:.6f}`, `review` if `{summary['thresholds']['t_low']:.6f} <= p < {summary['thresholds']['t_high']:.6f}`, `reject` if `p >= {summary['thresholds']['t_high']:.6f}` (`C_FN={summary['costs']['C_FN']}`, `C_FP={summary['costs']['C_FP']}`, `C_REVIEW={summary['costs']['C_REVIEW']}`, perfect-review cost idealization). Two-way view contrasts **auto-approved** (`approve`) vs. **not auto-approved** (`review + reject`).",
        f"- **Excluded / Small Groups Privacy Rule:** For `CODE_GENDER`, **`{summary['excluded_counts']['gender_nan']}` rows** set to `NaN` on Day 3 (`CODE_GENDER == 'XNA'`) are excluded from the `F`/`M` comparison and noted explicitly. Across all groupings, any subgroup with `n < {MIN_GROUP_SIZE:,}` is flagged **`too small to read`** and its rate breakdowns are suppressed.",
        f"- **Uncertainty Quantification:** All subgroup point estimates and differences relative to the largest subgroup carry **`{N_BOOTSTRAP:,}`-resample subgroup-stratified bootstrap 95% confidence intervals** (`SEED = {SEED}`).",
        "",
        "## 3. Per-Group Metrics: Gender, Age Bands, Intersections & Secondary Groups",
        "",
        "### 3A. Gender (`CODE_GENDER`, excluding 2 missing/XNA rows)",
        *_build_group_table_md(g_res),
        "",
        "### 3B. Age Bands (`age = -DAYS_BIRTH / 365.25`)",
        *_build_group_table_md(a_res),
        "",
        "### 3C. Intersection: Gender x Age Band",
        *_build_secondary_table_md(inter_res),
        "",
        "### 3D. Secondary Descriptive Groups (Education, Family Status, Children)",
        "#### Education (`NAME_EDUCATION_TYPE`)",
        *_build_secondary_table_md(edu_res),
        "",
        "#### Family Status (`NAME_FAMILY_STATUS`)",
        *_build_secondary_table_md(fam_res),
        "",
        "#### Parental Status (`CNT_CHILDREN > 0`)",
        *_build_secondary_table_md(child_res),
        "",
        "Figures: `reports/50_zone_shares_by_gender_age.png`, `reports/51_error_rates_by_group.png`.",
        "",
        "## 4. Gap Summary and Plain-Language Reading",
        "",
        "### 4A. Gender Gaps (`M` vs. Reference `F`)",
        *_build_gap_table_md(g_gap),
        "",
        "### 4B. Age Band Gaps (vs. Reference Largest Band)",
        *_build_gap_table_md(a_gap),
        "",
        "### Plain-Language Reading & Fundamental Metric Trade-Off",
        f"- **What the gaps show:** Observed default base rates differ meaningfully across groups in the historical training data (`M` `{g_res['M']['metrics']['default_rate']*100:.2f}%` vs. `F` `{g_res['F']['metrics']['default_rate']*100:.2f}%`; age bands range from `{a_def_rng.get('min_val', 0.0):.2f}%` for `{a_def_rng.get('min_group')}` to `{a_def_rng.get('max_val', 0.0):.2f}%` for `{a_def_rng.get('max_group')}`). Because the frozen single-threshold policy maps calibrated risk scores uniformly across all applicants, higher-default-rate groups receive lower auto-approval rates (`M` vs. `F`: `{m_dp:+.2f} pp`, DIR `{m_dir:.3f}`; age approval spread `{a_app_rng.get('spread', 0.0):.2f} pp`), higher rates of good customers blocked/reviewed (`M` vs. `F`: `{m_blk:+.2f} pp`), and higher defaulter capture recall (`M` vs. `F`: `{m_rec:+.2f} pp`).",
        "- **Why one gap does not automatically prove a model defect (impossibility trade-off):** By the Chouldechova / Kleinberg impossibility theorem for risk scores, whenever true base default rates differ between two groups and predictions are less than oracle-perfect, **calibration within groups, equal approval rates (demographic parity), and equal false-positive/false-negative error rates (equalized odds) cannot all hold simultaneously**. Choosing one single threshold across well-calibrated probabilities optimizes **within-group calibration** (equal meaning of a 20% predicted risk score across groups) while necessarily leaving gaps in approval rates, false-positive shares, and recall.",
        "",
        "Figures: `reports/53_gap_summary.png`.",
        "",
        "## 5. Within-Group Calibration (5-Bin Quantile & 10-Bin Equal-Width ECE)",
        "| Group | n | Mean Pred | Observed Default Rate | Calibration-in-Large Diff | ECE (10 Equal-Width) | ECE (5 Quantile) | Max 5-Bin Error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for prefix, tbl in [("Gender", g_res), ("Age", a_res)]:
        for g_name, info in tbl.items():
            if info["too_small_to_read"]:
                continue
            m = info["metrics"]
            cal = info["calibration"]
            lines.append(
                f"| {prefix}: `{g_name}` | {info['n']:,} | {m['mean_pred_cal']*100:.2f}% | {m['default_rate']*100:.2f}% | "
                f"{m['cal_in_the_large_diff_pp']:+.2f} pp | {cal['ece_equal_width_10bin']:.4f} | "
                f"{cal['ece_equal_freq_5bin']:.4f} | {cal['max_bin_error']*100:.2f} pp |"
            )

    all_valid_ga = [
        info for info in [*g_res.values(), *a_res.values()] if not info["too_small_to_read"]
    ]
    max_ga_ece = max(
        (float(info["calibration"]["ece_equal_width_10bin"]) for info in all_valid_ga),
        default=0.0,
    )
    min_ga_ece = min(
        (float(info["calibration"]["ece_equal_width_10bin"]) for info in all_valid_ga),
        default=0.0,
    )

    lines.extend([
        "",
        f"Within-group expected calibration error stays low across every gender and age group (`ECE_ew` ranges from `{min_ga_ece:.4f}` to `{max_ga_ece:.4f}`), confirming that calibrated risk scores correspond closely to observed default rates inside each subgroup (closest to satisfying predictive parity / calibration-within-groups, see `reports/52_calibration_by_group.png`).",
        "",
        "## 6. Proxy Study Results (205 Model Inputs Only)",
        f"- **Predicting Excluded Gender (`M` vs. `F`, 3-fold OOF):** **`ROC-AUC = {proxy['gender_task']['oof_roc_auc']:.4f}`** (`CV mean = {proxy['gender_task']['cv_roc_auc_mean']:.4f} +/- {proxy['gender_task']['cv_roc_auc_std']:.4f}`). Top gain proxies: "
        + ", ".join(f"`{r['feature']}` ({r['gain_share']*100:.1f}%)" for r in proxy["gender_task"]["top_10_gain_features"][:5])
        + ".",
        f"- **Predicting Excluded Age Band (`under 30` vs. `30+`, 3-fold OOF):** **`ROC-AUC = {proxy['age_under30_task']['oof_roc_auc']:.4f}`** (`CV mean = {proxy['age_under30_task']['cv_roc_auc_mean']:.4f} +/- {proxy['age_under30_task']['cv_roc_auc_std']:.4f}`). Top gain proxies: "
        + ", ".join(f"`{r['feature']}` ({r['gain_share']*100:.1f}%)" for r in proxy["age_under30_task"]["top_10_gain_features"][:5])
        + ".",
        f"- **Spearman Rank Correlations with Official OOF Score:** calibrated risk vs. age (years) **`rho = {sp['cal_risk_vs_age_years']['rho']:+.4f}`**; vs. `under 30` (`0/1`) **`rho = {sp['cal_risk_vs_under30_1_0']['rho']:+.4f}`**; vs. binary gender (`M=1, F=0`) **`rho = {sp['cal_risk_vs_gender_M1_F0']['rho']:+.4f}`** (raw risk vs. age `rho = {sp['raw_risk_vs_age_years']['rho']:+.4f}`, raw vs. gender `rho = {sp['raw_risk_vs_gender_M1_F0']['rho']:+.4f}`).",
        "- **Interpretation:** Both proxy AUCs are substantially above `0.50`, demonstrating empirically that dropping `CODE_GENDER` and `DAYS_BIRTH` removes direct attribute usage while correlated vehicle ownership, external bureau scores, document flags, and employment tenure still encode strong signal associated with demographic attributes (`reports/54_proxy_auc.png`).",
        "",
        "| Rank | Predict Gender (`M` vs `F`) Feature | Gain Share | Predict Age `< 30` Feature | Gain Share |",
        "| ---: | --- | ---: | --- | ---: |",
    ])
    for i in range(10):
        fg = proxy["gender_task"]["top_10_gain_features"][i]
        fa = proxy["age_under30_task"]["top_10_gain_features"][i]
        lines.append(
            f"| {i+1} | `{fg['feature']}` | {fg['gain_share']*100:.2f}% | `{fa['feature']}` | {fa['gain_share']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 7. Governance & Remediation Options (Documented Only — NOT Applied)",
        "- **Collect & verify richer coverage on under-represented subgroups:** Expand data collection or human review feedback loops on small categories flagged `too small to read` (`n < 1,000`) before forming policy expectations.",
        "- **Production monitoring & drift alerting (Day 24):** Track subgroup approval rates, within-group ECE, and error-rate differences continuously alongside overall drift.",
        "- **Legal & compliance review of decision thresholds & proxy features:** Review credit-policy tradeoffs (`C_FN / C_FP` and review capacity) and proxy feature rationale (`OWN_CAR_AGE`, `EXT_SOURCE_*`, occupation/industry) with risk governance and counsel.",
        "- **Periodic within-group calibration audits:** Re-check group calibration whenever underlying underwriting populations shift.",
        "- **Legal constraints on attribute-aware remedies:** Using protected attributes directly in scoring or applying group-specific decision thresholds is restricted or prohibited under fair-lending laws in many jurisdictions (e.g., ECOA / Regulation B) and could only be considered under explicit legal counsel (e.g., legitimate Special Purpose Credit Programs).",
        "",
        "## 8. Limitations",
        "- This audit analyzes 5-fold out-of-fold predictions on the historical 85% training split (`n = 261,384`); future populations could exhibit different feature relationships.",
        "- Gender is restricted to the binary `F`/`M` coding present in the source table (`2` unspecified/`XNA` rows excluded after Day 3 cleaning).",
        "- Discretizing age into 10-year bands simplifies continuous life-stage variation.",
        "- Historical `TARGET` default outcomes themselves reflect past underwriting approvals, pricing, and servicing decisions (historical underwriting selection effects in observed outcomes).",
        "- All metrics and proxy AUCs quantify statistical associations rather than causal relationships or legal compliance determinations.",
        "",
        "## 9. Five-Line Executive Summary (For README)",
        "1. Audited Day 10 calibrated XGBoost OOF predictions (`n = 261,384`, frozen thresholds `[0.1320, 0.2902)`) across gender, age, family/education, and intersections without touching held-out data.",
        f"2. Observed default base-rate differences (`M` {g_res['M']['metrics']['default_rate']*100:.2f}% vs. `F` {g_res['F']['metrics']['default_rate']*100:.2f}%; age bands {a_def_rng.get('min_val', 0.0):.2f}%–{a_def_rng.get('max_val', 0.0):.2f}%) correspond to approval gaps ({m_dp:+.2f} pp for `M`; {a_app_rng.get('spread', 0.0):.2f} pp range across age) and blocked-good / recall gaps.",
        f"3. Because base rates differ across groups, calibration within groups holds closely (`ECE_ew` `{min_ga_ece:.4f}`–`{max_ga_ece:.4f}`) while approval and error rates necessarily trade off under a single threshold.",
        f"4. Dropping protected columns did not remove demographic signal: 3-fold XGBoost proxies predicted gender (`OOF ROC-AUC = {proxy['gender_task']['oof_roc_auc']:.4f}`) and age `< 30` (`OOF ROC-AUC = {proxy['age_under30_task']['oof_roc_auc']:.4f}`) from the 205 non-sensitive model inputs alone.",
        "5. Results are strictly descriptive (`differences` / `associations`, no causal claims or post-hoc model changes); tiny groups `< 1,000` are suppressed as `too small to read`.",
        "",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


def run_fairness_audit(
    *,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    categories_path: Path = DEFAULT_CATEGORIES_OUT_PATH,
    cal_oof_path: Path = DEFAULT_CALIBRATED_OOF_OUT_PATH,
    raw_oof_path: Path = DEFAULT_RAW_OOF_PATH,
    thresholds_path: Path = DEFAULT_POLICY_THRESHOLDS_PATH,
    summary_out_path: Path = DEFAULT_FAIRNESS_SUMMARY_JSON,
    report_out_path: Path = DEFAULT_FAIRNESS_REPORT_MD,
    plot_zones_path: Path = DEFAULT_PLOT_ZONES,
    plot_errors_path: Path = DEFAULT_PLOT_ERRORS,
    plot_cal_path: Path = DEFAULT_PLOT_CAL,
    plot_gaps_path: Path = DEFAULT_PLOT_GAPS,
    plot_proxy_path: Path = DEFAULT_PLOT_PROXY,
    n_bootstrap: int = N_BOOTSTRAP,
    min_group_size: int = MIN_GROUP_SIZE,
    seed: int = SEED,
    skip_proxy: bool = False,
) -> dict[str, Any]:
    """Execute complete Day 12 subgroup fairness, gap, calibration, and proxy audit."""
    t_start = time.perf_counter()
    print("=== Day 12 Responsible-AI Fairness & Proxy Audit (Train OOF Only) ===", flush=True)

    df_sens = load_audit_columns(features_train_path)
    p_cal = np.asarray(np.load(cal_oof_path), dtype=np.float64)
    p_raw = np.asarray(np.load(raw_oof_path), dtype=np.float64)
    thresholds = load_policy_thresholds(thresholds_path)
    t_low = float(thresholds["t_low"])
    t_high = float(thresholds["t_high"])
    cost_cfg = dict(thresholds["costs"])

    if len(df_sens) != len(p_cal) or len(df_sens) != len(p_raw):
        raise ValueError("Row length mismatch between features_train.parquet and OOF predictions.")

    y_arr = df_sens["TARGET"].to_numpy(dtype=np.int64)
    decisions = apply_policy(p_cal, thresholds)

    # Derive audit grouping labels
    gender_raw = df_sens["CODE_GENDER"].astype("object")
    gender_clean = gender_raw.where(gender_raw.isin(["F", "M"]), other=np.nan)
    n_gender_nan = int(gender_clean.isna().sum())

    age_years = -df_sens["DAYS_BIRTH"].to_numpy(dtype=np.float64) / 365.25
    age_bands = assign_age_band(age_years)

    children_series = pd.Series(
        np.where(df_sens["CNT_CHILDREN"].to_numpy(dtype=np.float64) > 0, "has_children", "no_children"),
        dtype="object",
    )
    edu_series = df_sens["NAME_EDUCATION_TYPE"].astype("object").fillna("Missing")
    fam_series = df_sens["NAME_FAMILY_STATUS"].astype("object").fillna("Missing")

    inter_vals = [
        f"{g} | {a}" if pd.notna(g) else np.nan
        for g, a in zip(gender_clean.tolist(), age_bands.tolist())
    ]
    inter_series = pd.Series(inter_vals, dtype="object")
    inter_order = [f"{g} | {a}" for g in GENDER_ORDER for a in AGE_BAND_ORDER]

    print(
        f"Loaded audit cols n={len(df_sens):,} (excluded gender NaN/XNA={n_gender_nan}), RSS={_get_peak_rss_mb():.1f} MB",
        flush=True,
    )

    g_res, g_boot = compute_group_metrics(
        y_arr, p_cal, decisions, gender_clean, p_raw=p_raw,
        group_order=GENDER_ORDER, cost_config=cost_cfg,
        min_group_size=min_group_size, n_bootstrap=n_bootstrap, seed=seed,
    )
    a_res, a_boot = compute_group_metrics(
        y_arr, p_cal, decisions, age_bands, p_raw=p_raw,
        group_order=AGE_BAND_ORDER, cost_config=cost_cfg,
        min_group_size=min_group_size, n_bootstrap=n_bootstrap, seed=seed + 100,
    )
    inter_res, inter_boot = compute_group_metrics(
        y_arr, p_cal, decisions, inter_series, p_raw=p_raw,
        group_order=inter_order, cost_config=cost_cfg,
        min_group_size=min_group_size, n_bootstrap=n_bootstrap, seed=seed + 200,
    )
    edu_res, edu_boot = compute_group_metrics(
        y_arr, p_cal, decisions, edu_series, p_raw=p_raw,
        cost_config=cost_cfg,
        min_group_size=min_group_size, n_bootstrap=n_bootstrap, seed=seed + 300,
    )
    fam_res, fam_boot = compute_group_metrics(
        y_arr, p_cal, decisions, fam_series, p_raw=p_raw,
        cost_config=cost_cfg,
        min_group_size=min_group_size, n_bootstrap=n_bootstrap, seed=seed + 400,
    )
    child_res, child_boot = compute_group_metrics(
        y_arr, p_cal, decisions, children_series, p_raw=p_raw,
        group_order=CHILDREN_ORDER, cost_config=cost_cfg,
        min_group_size=min_group_size, n_bootstrap=n_bootstrap, seed=seed + 500,
    )

    g_gap = compute_gap_summaries(g_res, g_boot)
    a_gap = compute_gap_summaries(a_res, a_boot)
    inter_gap = compute_gap_summaries(inter_res, inter_boot)
    edu_gap = compute_gap_summaries(edu_res, edu_boot)
    fam_gap = compute_gap_summaries(fam_res, fam_boot)
    child_gap = compute_gap_summaries(child_res, child_boot)

    del df_sens, g_boot, a_boot, inter_boot, edu_boot, fam_boot, child_boot
    gc.collect()

    proxy_summary = (
        run_proxy_study(features_train_path, categories_path, p_cal, p_raw, seed=seed)
        if not skip_proxy
        else {"skipped": True}
    )

    _plot_zone_shares(g_res, a_res, out_path=plot_zones_path)
    _plot_error_rates(g_res, a_res, out_path=plot_errors_path)
    _plot_calibration_by_group(g_res, a_res, out_path=plot_cal_path)
    _plot_gap_summary(g_gap, a_gap, out_path=plot_gaps_path)
    if not skip_proxy:
        _plot_proxy_auc(proxy_summary, out_path=plot_proxy_path)

    summary_payload: dict[str, Any] = {
        "audited_at": dt.datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "min_group_size": min_group_size,
        "n_rows": int(len(y_arr)),
        "overall_default_rate": float(y_arr.mean()),
        "held_out_test_used": False,
        "excluded_counts": {"gender_nan": n_gender_nan},
        "thresholds": {"t_low": t_low, "t_high": t_high},
        "costs": cost_cfg,
        "groups": {
            "gender": g_res,
            "age_band": a_res,
            "gender_x_age_band": inter_res,
            "education_type": edu_res,
            "family_status": fam_res,
            "has_children": child_res,
        },
        "gaps": {
            "gender": g_gap,
            "age_band": a_gap,
            "gender_x_age_band": inter_gap,
            "education_type": edu_gap,
            "family_status": fam_gap,
            "has_children": child_gap,
        },
        "proxy_study": proxy_summary,
        "figures": [
            str(plot_zones_path),
            str(plot_errors_path),
            str(plot_cal_path),
            str(plot_gaps_path),
            str(plot_proxy_path),
        ],
        "runtime_seconds": round(float(time.perf_counter() - t_start), 2),
        "peak_rss_mb": _get_peak_rss_mb(),
    }

    summary_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_out_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    write_fairness_report(summary_payload, out_path=report_out_path)

    print("\n--- Gender & Age Summary ---", flush=True)
    for label, tbl in [("Gender", g_res), ("Age", a_res)]:
        for g_name, info in tbl.items():
            if info["too_small_to_read"]:
                print(f"  {label:6s} {g_name:12s}: n={info['n']:,} [TOO SMALL TO READ]", flush=True)
                continue
            m = info["metrics"]
            print(
                f"  {label:6s} {g_name:12s}: n={info['n']:>7,} | def={m['default_rate']:.2%} | "
                f"app={m['approval_rate']:.2%} rev={m['review_rate']:.2%} rej={m['reject_rate']:.2%} | "
                f"blk_good={m['not_auto_approved_among_neg']:.2%} caught={m['caught_among_pos']:.2%} | "
                f"AUC={m['roc_auc']:.4f} ECE_ew={info['calibration']['ece_equal_width_10bin']:.4f}",
                flush=True,
            )
    if not skip_proxy:
        print(
            f"\nProxy OOF ROC-AUC: Gender(M/F)={proxy_summary['gender_task']['oof_roc_auc']:.4f} | "
            f"Age(<30)={proxy_summary['age_under30_task']['oof_roc_auc']:.4f}",
            flush=True,
        )
    print(
        f"Saved: {summary_out_path}, {report_out_path}, 50..54_*.png | "
        f"runtime={summary_payload['runtime_seconds']:.1f}s | RSS={summary_payload['peak_rss_mb']:.1f} MB",
        flush=True,
    )
    return summary_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Day 12 fairness & proxy audit on train OOF only.")
    parser.add_argument("--skip-proxy", action="store_true", help="Skip 205-feature proxy study.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_fairness_audit(skip_proxy=bool(args.skip_proxy))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
