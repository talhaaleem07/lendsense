"""Day 11 Steps 2 & 3: Artifact freeze and single held-out test evaluation.

Guarantees:
1. `--freeze` hashes all frozen Day 10-11 model/calibrator/threshold/category
   artifacts into `models/frozen_hashes.json`, computes the 95% stratified
   bootstrap interval around the train CV OOF ROC-AUC estimate, and writes
   `reports/test_protocol.md` strictly BEFORE touching test data.
2. `--evaluate-once` refuses to run if `models/.test_evaluated` already exists,
   verifies every frozen SHA-256 hash BEFORE loading `data/features_test.parquet`,
   reads test data once, computes raw/calibrated metrics, top-K capture/lift,
   zone policy costs & baselines, 1000-resample stratified bootstrap CIs,
   CV-vs-test comparison, red-flag checks, and secondary model test AUCs,
   writes `reports/test_results.json` and plots `reports/40_..42_*.png`,
   re-verifies hashes unchanged, and creates `models/.test_evaluated`.
   If an error occurs AFTER test data was read, `models/.test_evaluated` is
   still written noting the failed read.

Usage:
    python -m src.final_eval --freeze
    python -m src.final_eval --evaluate-once
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.calibration import (
    DEFAULT_CALIBRATOR_OUT_PATH,
    DEFAULT_RAW_OOF_PATH,
    evaluate_probability_metrics,
    load_target_only,
)
from src.features import DEFAULT_FEATURES_TRAIN_PATH, DROP_COLS, _get_peak_rss_mb
from src.final_model import (
    DEFAULT_FINAL_META_PATH,
    DEFAULT_LOGREG_FINAL_PATH,
    DEFAULT_MLP_FINAL_PATH,
    DEFAULT_MLP_PREP_PATH,
    DEFAULT_XGB_FINAL_PATH,
    DEFAULT_XGB_TUNED_SUMMARY_PATH,
)
from src.mlp_cv import (
    TabularRiskMLP,
    _predict_in_batches,
    configure_torch_threads,
    encode_categoricals_with_vocab,
)
from src.policy import (
    DEFAULT_COST_CONFIG,
    DEFAULT_POLICY_THRESHOLDS_PATH,
    evaluate_policy_cost,
    load_policy_thresholds,
    theoretical_single_cutoff,
)
from src.xgb_cv import (
    DEFAULT_CATEGORIES_OUT_PATH,
    SEED,
    apply_categories,
    detect_categorical_columns,
    load_categories,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_FEATURES_TEST_PATH = PROJECT_ROOT / "data" / "features_test.parquet"
DEFAULT_FROZEN_HASHES_PATH = PROJECT_ROOT / "models" / "frozen_hashes.json"
DEFAULT_TEST_LOCK_PATH = PROJECT_ROOT / "models" / ".test_evaluated"
DEFAULT_TEST_PROTOCOL_PATH = PROJECT_ROOT / "reports" / "test_protocol.md"
DEFAULT_TEST_RESULTS_PATH = PROJECT_ROOT / "reports" / "test_results.json"

DEFAULT_PLOT_ROC_PR = PROJECT_ROOT / "reports" / "40_test_roc_pr.png"
DEFAULT_PLOT_CAL = PROJECT_ROOT / "reports" / "41_test_calibration.png"
DEFAULT_PLOT_ZONES = PROJECT_ROOT / "reports" / "42_test_zones.png"

N_BOOTSTRAP = 1000


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using chunked reads."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _fast_roc_auc(y_pos_first: np.ndarray, scores: np.ndarray, n_pos: int, n_neg: int) -> float:
    """Exact tie-aware ROC-AUC for arrays whose first n_pos entries are positives."""
    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(ranks[:n_pos].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def stratified_bootstrap_roc_auc_only(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, Any]:
    """Stratified 1,000-resample bootstrap 95% CI for ROC-AUC (deterministic by seed)."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(scores, dtype=np.float64)
    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Bootstrap requires both positive and negative samples.")

    rng = np.random.default_rng(seed)
    aucs = np.empty(n_bootstrap, dtype=np.float64)
    y_pos_first = np.empty(n_pos + n_neg, dtype=np.int8)
    y_pos_first[:n_pos] = 1
    y_pos_first[n_pos:] = 0

    for b in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        b_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        s_b = np.concatenate([p_arr[b_pos], p_arr[b_neg]])
        aucs[b] = _fast_roc_auc(y_pos_first, s_b, n_pos, n_neg)

    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "point_estimate": float(roc_auc_score(y_arr, p_arr)),
        "mean": float(aucs.mean()),
        "std": float(aucs.std(ddof=1)),
        "ci_95_low": float(lo),
        "ci_95_high": float(hi),
    }


def stratified_bootstrap_test_metrics(
    y_true: np.ndarray,
    p_raw: np.ndarray,
    p_cal: np.ndarray,
    t_low: float,
    t_high: float,
    cost_config: dict[str, float] | None = None,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, Any]:
    """Stratified bootstrap 95% CIs on test ROC-AUC, PR-AUC, Brier, and policy cost."""
    cfg = dict(DEFAULT_COST_CONFIG)
    if cost_config:
        cfg.update(cost_config)
    c_fn = float(cfg["C_FN"])
    c_fp = float(cfg["C_FP"])
    c_rev = float(cfg["C_REVIEW"])

    y_arr = np.asarray(y_true, dtype=np.int64)
    raw_arr = np.asarray(p_raw, dtype=np.float64)
    cal_arr = np.asarray(p_cal, dtype=np.float64)
    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n_total = n_pos + n_neg
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Stratified bootstrap requires both positive and negative examples.")

    y_boot = np.empty(n_total, dtype=np.int8)
    y_boot[:n_pos] = 1
    y_boot[n_pos:] = 0

    rng = np.random.default_rng(seed)
    metrics_vecs = {
        "raw_roc_auc": np.empty(n_bootstrap, dtype=np.float64),
        "raw_pr_auc": np.empty(n_bootstrap, dtype=np.float64),
        "raw_brier": np.empty(n_bootstrap, dtype=np.float64),
        "cal_roc_auc": np.empty(n_bootstrap, dtype=np.float64),
        "cal_pr_auc": np.empty(n_bootstrap, dtype=np.float64),
        "cal_brier": np.empty(n_bootstrap, dtype=np.float64),
        "policy_cost_per_app": np.empty(n_bootstrap, dtype=np.float64),
    }

    for b in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        b_neg = rng.choice(neg_idx, size=n_neg, replace=True)

        raw_pos = raw_arr[b_pos]
        raw_neg = raw_arr[b_neg]
        raw_b = np.concatenate([raw_pos, raw_neg])

        cal_pos = cal_arr[b_pos]
        cal_neg = cal_arr[b_neg]
        cal_b = np.concatenate([cal_pos, cal_neg])

        metrics_vecs["raw_roc_auc"][b] = _fast_roc_auc(y_boot, raw_b, n_pos, n_neg)
        metrics_vecs["raw_pr_auc"][b] = float(average_precision_score(y_boot, raw_b))
        metrics_vecs["raw_brier"][b] = float(np.mean((raw_b - y_boot) ** 2))

        metrics_vecs["cal_roc_auc"][b] = _fast_roc_auc(y_boot, cal_b, n_pos, n_neg)
        metrics_vecs["cal_pr_auc"][b] = float(average_precision_score(y_boot, cal_b))
        metrics_vecs["cal_brier"][b] = float(np.mean((cal_b - y_boot) ** 2))

        app_pos = int(np.sum(cal_pos < t_low))
        rev_cnt = int(np.sum((cal_pos >= t_low) & (cal_pos < t_high))) + int(
            np.sum((cal_neg >= t_low) & (cal_neg < t_high))
        )
        rej_neg = int(np.sum(cal_neg >= t_high))
        tot_cost = (c_fn * app_pos) + (c_rev * rev_cnt) + (c_fp * rej_neg)
        metrics_vecs["policy_cost_per_app"][b] = tot_cost / n_total

    summary: dict[str, Any] = {
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }
    for key, arr in metrics_vecs.items():
        lo, hi = np.percentile(arr, [2.5, 97.5])
        summary[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
            "ci_95_low": float(lo),
            "ci_95_high": float(hi),
        }
    return summary


def compute_topk_capture_lift(
    y_true: np.ndarray,
    probs: np.ndarray,
    fractions: tuple[float, ...] = (0.10, 0.20),
) -> dict[str, dict[str, float | int | bool]]:
    """Compute tie-aware top-K% defaulter capture rate and lift over baseline rate."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    n_total = len(y_arr)
    total_pos = int(y_arr.sum())
    base_rate = float(y_arr.mean())

    out: dict[str, dict[str, float | int | bool]] = {}
    order = np.argsort(-p_arr, kind="mergesort")
    p_desc = p_arr[order]

    for frac in fractions:
        k = max(1, int(round(frac * n_total)))
        cutoff_val = float(p_desc[k - 1])
        above_mask = p_arr > cutoff_val
        eq_mask = p_arr == cutoff_val
        n_above = int(above_mask.sum())
        n_eq = int(eq_mask.sum())
        pos_above = int(y_arr[above_mask].sum())
        pos_eq = int(y_arr[eq_mask].sum())

        need_from_eq = k - n_above
        expected_tp = float(pos_above) + (need_from_eq * (pos_eq / n_eq) if n_eq > 0 else 0.0)
        capture_rate = (expected_tp / total_pos) if total_pos > 0 else 0.0
        selected_rate = expected_tp / k
        lift = (selected_rate / base_rate) if base_rate > 0 else 0.0

        key = f"top_{int(round(frac * 100))}pct"
        out[key] = {
            "k": int(k),
            "share": float(k / n_total),
            "cutoff_prob": cutoff_val,
            "tied_at_cutoff_count": int(n_eq),
            "boundary_has_ties": bool(n_eq > 1 and need_from_eq < n_eq),
            "expected_defaulters_captured": float(expected_tp),
            "capture_rate": float(capture_rate),
            "selected_default_rate": float(selected_rate),
            "lift": float(lift),
        }
    return out


def compute_binary_cutoff_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    cutoff: float,
    *,
    name: str,
) -> dict[str, Any]:
    """Compute precision, recall, F1, accuracy, and warning at p >= cutoff."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    pred_pos = np.asarray(probs, dtype=np.float64) >= float(cutoff)
    tp = int(np.sum(pred_pos & (y_arr == 1)))
    fp = int(np.sum(pred_pos & (y_arr == 0)))
    fn = int(np.sum((~pred_pos) & (y_arr == 1)))
    tn = int(np.sum((~pred_pos) & (y_arr == 0)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / len(y_arr)
    trivial_always_approve_acc = float(1.0 - y_arr.mean())

    return {
        "name": name,
        "cutoff": float(cutoff),
        "predicted_positive_count": int(tp + fp),
        "predicted_positive_share": float((tp + fp) / len(y_arr)),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(acc),
        "trivial_always_approve_accuracy": trivial_always_approve_acc,
        "accuracy_warning": (
            f"Trivial 'always approve' baseline already achieves accuracy={trivial_always_approve_acc:.4f} "
            "due to 8.07% class imbalance; use ROC-AUC, PR-AUC, and expected cost instead."
        ),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _required_frozen_paths(
    *,
    xgb_path: Path = DEFAULT_XGB_FINAL_PATH,
    meta_path: Path = DEFAULT_FINAL_META_PATH,
    calibrator_path: Path = DEFAULT_CALIBRATOR_OUT_PATH,
    thresholds_path: Path = DEFAULT_POLICY_THRESHOLDS_PATH,
    categories_path: Path = DEFAULT_CATEGORIES_OUT_PATH,
    logreg_path: Path = DEFAULT_LOGREG_FINAL_PATH,
    mlp_pt_path: Path = DEFAULT_MLP_FINAL_PATH,
    mlp_prep_path: Path = DEFAULT_MLP_PREP_PATH,
) -> list[tuple[str, Path, bool]]:
    return [
        ("xgb_final", xgb_path, True),
        ("final_model_meta", meta_path, True),
        ("calibrator_isotonic", calibrator_path, True),
        ("policy_thresholds", thresholds_path, True),
        ("categories", categories_path, True),
        ("logreg_final", logreg_path, False),
        ("mlp_final", mlp_pt_path, False),
        ("mlp_final_preprocessor", mlp_prep_path, False),
    ]


def write_test_protocol(
    frozen_payload: dict[str, Any],
    meta_payload: dict[str, Any],
    thresholds_payload: dict[str, Any],
    *,
    out_path: Path = DEFAULT_TEST_PROTOCOL_PATH,
) -> Path:
    """Write pre-evaluation locked test protocol to reports/test_protocol.md."""
    cv_ci = frozen_payload.get("cv_oof_roc_auc_bootstrap_95", {})
    ci_str = (
        f"[{cv_ci.get('ci_95_low', 0.0):.4f}, {cv_ci.get('ci_95_high', 0.0):.4f}]"
        if cv_ci
        else "n/a"
    )
    rows = []
    for name, info in frozen_payload["artifacts"].items():
        rows.append(
            f"| `{name}` | `{info['relative_path']}` | {info['size_bytes']:,} | `{info['sha256']}` |"
        )
    hash_table = "\n".join(rows)

    costs = thresholds_payload["costs"]
    content = f"""# LendSense — Day 11 Locked Held-Out Test Protocol

**Frozen Timestamp:** `{frozen_payload['frozen_at']}`  
**One-Time Evaluation Rule:** `data/features_test.parquet` (`46,127` rows) may be evaluated **EXACTLY ONCE** via `python -m src.final_eval --evaluate-once`. No hyperparameter, feature, calibrator, threshold, or model choice may be altered after evaluation begins. Any crash occurring after the test file has been read still creates `models/.test_evaluated` and is logged.

## 1. Frozen Official Pipeline
- **Official Model:** Tuned XGBoost trained on `100%` of `data/features_train.parquet` (`n = {meta_payload['n_train_rows']:,}`, `n_features = {meta_payload['n_features']}`, `DROP_COLS` excluded, fixed category vocabularies from `models/categories.json` with unseen levels mapped to `NaN`).
- **Fixed Hyperparameters:** `n_estimators = {meta_payload['n_estimators']}` (`round(mean best_iteration=1676.2) + 1`, no early stopping), `learning_rate = 0.02`, `max_depth = {meta_payload['params']['max_depth']}`, `min_child_weight = {meta_payload['params']['min_child_weight']:.4f}`, `subsample = {meta_payload['params']['subsample']:.4f}`, `colsample_bytree = {meta_payload['params']['colsample_bytree']:.4f}`, `reg_lambda = {meta_payload['params']['reg_lambda']:.4f}`, `scale_pos_weight = 1`, `SEED = 42`.
- **Frozen Calibrator:** `models/calibrator_isotonic.joblib` (Isotonic Regression fit strictly on `261,384` train OOF predictions).
- **Frozen 3-Zone Policy (`models/policy_thresholds.json`):** `approve` if `p_cal < {thresholds_payload['t_low']:.6f}`, `review` if `{thresholds_payload['t_low']:.6f} <= p_cal < {thresholds_payload['t_high']:.6f}`, `reject` if `p_cal >= {thresholds_payload['t_high']:.6f}` (`C_FN = {costs['C_FN']}`, `C_FP = {costs['C_FP']}`, `C_REVIEW = {costs['C_REVIEW']}`, `review_capacity = {costs['review_capacity']:.0%}`, perfect-review idealization).
- **Secondary Comparison Models (Not Selected):** Full-train `LogisticRegression + all tables` (`C=0.1`) and full-train `PyTorch MLP` (`6` fixed epochs from median `best_epoch`) scored solely for Test column comparison.

## 2. Frozen Artifact SHA-256 Checksums
| Artifact Key | Path | Bytes | SHA-256 |
| --- | --- | ---: | --- |
{hash_table}

## 3. Metrics & Uncertainty Pre-Registered for Reporting
- **Official Model (Raw & Calibrated):** ROC-AUC, PR-AUC (with PR-AUC random baseline = test default rate), Brier score, log-loss, ECE (10 equal-width and 10 equal-frequency bins), max decile error, mean predicted vs. actual default rate, 10-decile calibration table, top-10% and top-20% defaulter capture rates & lift.
- **Policy Evaluation (Frozen Thresholds):** Zone shares & default rates (`approve`, `review`, `reject`), expected cost per applicant vs. baselines (`approve everyone`, `reject everyone`, single theoretical cutoff `p* = 1/6`), precision/recall/F1 at `p* = 1/6` and at `t_high`, plus accuracy alongside the trivial always-approve baseline warning (`~0.919`).
- **Bootstrap Uncertainty & CV Comparison:** `1,000`-resample stratified bootstrap (`SEED = 42`) 95% intervals for test ROC-AUC, PR-AUC, Brier score, and cost per applicant; comparison against 5-fold CV (`0.7861 +/- 0.0040`, train OOF 95% bootstrap CI `{ci_str}`).

## 4. Red-Flag Criteria (Investigate by Reading Only — Never Retune)
1. **Leakage Flag:** Held-out test `ROC-AUC > 0.82`.
2. **Generalization / Drift Flag:** Held-out test `ROC-AUC < 0.76` (normal expectation is within `+/- 0.01` of `0.786`).
3. **Calibration Breakdown Flag:** Test calibrated ECE or max decile error materially worse than CV (`ECE_ew > 0.005` or `> 3x` CV ECE `0.000474`, or `max decile error > 2.0 pp`).
4. **Zone Ordering Inversion:** Actual zone default rates fail `approve < review < reject`.
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    return out_path


def freeze_artifacts(
    *,
    frozen_hashes_path: Path = DEFAULT_FROZEN_HASHES_PATH,
    protocol_out_path: Path = DEFAULT_TEST_PROTOCOL_PATH,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    raw_oof_path: Path = DEFAULT_RAW_OOF_PATH,
    xgb_path: Path = DEFAULT_XGB_FINAL_PATH,
    meta_path: Path = DEFAULT_FINAL_META_PATH,
    calibrator_path: Path = DEFAULT_CALIBRATOR_OUT_PATH,
    thresholds_path: Path = DEFAULT_POLICY_THRESHOLDS_PATH,
    categories_path: Path = DEFAULT_CATEGORIES_OUT_PATH,
    logreg_path: Path = DEFAULT_LOGREG_FINAL_PATH,
    mlp_pt_path: Path = DEFAULT_MLP_FINAL_PATH,
    mlp_prep_path: Path = DEFAULT_MLP_PREP_PATH,
    compute_cv_bootstrap: bool = True,
) -> dict[str, Any]:
    """Compute SHA-256 hashes of frozen artifacts and write protocol BEFORE test evaluation."""
    items = _required_frozen_paths(
        xgb_path=xgb_path,
        meta_path=meta_path,
        calibrator_path=calibrator_path,
        thresholds_path=thresholds_path,
        categories_path=categories_path,
        logreg_path=logreg_path,
        mlp_pt_path=mlp_pt_path,
        mlp_prep_path=mlp_prep_path,
    )

    artifacts_info: dict[str, Any] = {}
    for key, path, required in items:
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Required frozen artifact missing: {path}")
            continue
        try:
            rel_path = str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
        except ValueError:
            rel_path = str(path)
        artifacts_info[key] = {
            "relative_path": rel_path,
            "path": str(path.resolve()),
            "size_bytes": int(path.stat().st_size),
            "sha256": compute_sha256(path),
        }

    cv_oof_ci: dict[str, Any] | None = None
    if compute_cv_bootstrap and features_train_path.exists() and raw_oof_path.exists():
        y_train = load_target_only(features_train_path)
        oof_raw = np.load(raw_oof_path)
        cv_oof_ci = stratified_bootstrap_roc_auc_only(
            y_train,
            oof_raw,
            n_bootstrap=N_BOOTSTRAP,
            seed=SEED,
        )
        del y_train, oof_raw
        gc.collect()

    frozen_payload: dict[str, Any] = {
        "frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "artifacts": artifacts_info,
        "cv_oof_roc_auc_bootstrap_95": cv_oof_ci,
    }
    frozen_hashes_path.parent.mkdir(parents=True, exist_ok=True)
    with open(frozen_hashes_path, "w", encoding="utf-8") as f:
        json.dump(frozen_payload, f, indent=2)

    with open(meta_path, encoding="utf-8") as f:
        meta_payload = json.load(f)
    thresholds_payload = load_policy_thresholds(thresholds_path)
    write_test_protocol(
        frozen_payload,
        meta_payload,
        thresholds_payload,
        out_path=protocol_out_path,
    )
    print(f"Froze {len(artifacts_info)} artifacts -> {frozen_hashes_path}", flush=True)
    print(f"Wrote pre-evaluation protocol -> {protocol_out_path}", flush=True)
    if cv_oof_ci is not None:
        print(
            f"Train OOF 95% bootstrap ROC-AUC CI: [{cv_oof_ci['ci_95_low']:.4f}, {cv_oof_ci['ci_95_high']:.4f}]",
            flush=True,
        )
    return frozen_payload


def verify_frozen_hashes(
    frozen_hashes_path: Path = DEFAULT_FROZEN_HASHES_PATH,
    *,
    path_overrides: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Verify every frozen artifact matches its SHA-256 digest in frozen_hashes.json."""
    if not frozen_hashes_path.exists():
        raise FileNotFoundError(f"Frozen hash manifest not found: {frozen_hashes_path}. Run --freeze first.")
    with open(frozen_hashes_path, encoding="utf-8") as f:
        payload = json.load(f)

    mismatches: list[str] = []
    for key, expected in payload["artifacts"].items():
        path = path_overrides[key] if (path_overrides and key in path_overrides) else Path(expected["path"])
        if not path.exists():
            mismatches.append(f"{key}: missing file {path}")
            continue
        actual_hash = compute_sha256(path)
        if actual_hash != expected["sha256"]:
            mismatches.append(
                f"{key}: hash mismatch (expected {expected['sha256'][:12]}..., got {actual_hash[:12]}...)"
            )
    if mismatches:
        raise RuntimeError("Frozen artifact integrity check failed:\n  " + "\n  ".join(mismatches))
    return payload


def _write_lock_file(
    lock_path: Path,
    *,
    status: str,
    n_test_rows: int | None = None,
    hashes_verified_post_eval: bool = False,
    error: str | None = None,
) -> Path:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "n_test_rows": n_test_rows,
        "hashes_verified_post_eval": hashes_verified_post_eval,
        "error": error,
    }
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return lock_path


def _load_test_matrix_strict(
    features_test_path: Path,
    expected_feature_names: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load test parquet excluding DROP_COLS immediately and aligning columns strictly."""
    schema_names = pq.ParquetFile(features_test_path).schema_arrow.names
    if "TARGET" not in schema_names:
        raise KeyError(f"Expected 'TARGET' column in {features_test_path}")

    drop_except_target = set(DROP_COLS) - {"TARGET"}
    cols_to_read = [c for c in schema_names if c not in drop_except_target]
    df = pd.read_parquet(features_test_path, columns=cols_to_read)
    y_test = df["TARGET"].to_numpy(dtype=np.int64, copy=True)

    missing_feats = [c for c in expected_feature_names if c not in df.columns]
    if missing_feats:
        raise KeyError(f"Missing expected features in test matrix: {missing_feats[:10]}")

    X_test = df[expected_feature_names]
    del df
    gc.collect()

    leaked = [col for col in DROP_COLS if col in X_test.columns]
    if leaked:
        raise AssertionError(f"DROP_COLS leaked into test matrix: {leaked}")
    if "TARGET" in X_test.columns:
        raise AssertionError("TARGET leaked into test matrix.")

    cat_set = set(detect_categorical_columns(X_test))
    for col in X_test.columns:
        if col not in cat_set:
            if X_test[col].dtype != np.float32:
                X_test[col] = X_test[col].astype(np.float32)
            vals = X_test[col].to_numpy(dtype=np.float32, copy=False)
            if np.isinf(vals).any():
                raise AssertionError(f"Test column {col!r} contains +/-inf values.")
    return X_test, y_test


def _plot_test_roc_pr(
    y_test: np.ndarray,
    curves: dict[str, np.ndarray],
    out_path: Path = DEFAULT_PLOT_ROC_PR,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), facecolor="white")
    palette = {
        "XGBoost (tuned)": ("#1b4f72", "-", 2.3),
        "PyTorch MLP": ("#ff7f0e", "--", 1.8),
        "Logistic Regression + all": ("#2ca02c", "-.", 1.8),
    }

    for label, probs in curves.items():
        color, ls, lw = palette.get(label, ("#555555", ":", 1.6))
        roc = roc_auc_score(y_test, probs)
        pr = average_precision_score(y_test, probs)
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ax1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC={roc:.4f})")
        ax2.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{label} (PR={pr:.4f})")

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1.2, label="Random (0.5000)")
    ax1.set_title("Held-Out Test ROC Curves", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    ax1.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    base_rate = float(y_test.mean())
    ax2.axhline(base_rate, linestyle="--", color="#888888", linewidth=1.2, label=f"Random ({base_rate:.4f})")
    ax2.set_title("Held-Out Test Precision-Recall Curves", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Precision", fontsize=10, fontweight="bold")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_test_calibration(
    raw_metrics: dict[str, Any],
    cal_metrics: dict[str, Any],
    out_path: Path = DEFAULT_PLOT_CAL,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), facecolor="white")

    for label, metrics, color, marker in [
        ("Raw Test XGB", raw_metrics, "#7f8c8d", "o"),
        ("Frozen Isotonic", cal_metrics, "#1f77b4", "s"),
    ]:
        dec = pd.DataFrame(metrics["deciles"])
        ax1.plot(
            dec["mean_pred"],
            dec["actual_rate"],
            marker=marker,
            linewidth=2.0,
            color=color,
            label=f"{label} (ECE_ef={metrics['ece_equal_freq']:.4f})",
        )

    max_xy = max(
        max(r["actual_rate"] for r in raw_metrics["deciles"]),
        max(r["mean_pred"] for r in raw_metrics["deciles"]),
    ) * 1.08
    ax1.plot([0, max_xy], [0, max_xy], linestyle="--", color="#333333", linewidth=1.2, label="Perfect Calibration")
    ax1.set_xlim(0.0, max_xy)
    ax1.set_ylim(0.0, max_xy)
    ax1.set_title("Held-Out Test Reliability Diagram (10 Deciles)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Mean Predicted Default Probability", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Actual Test Default Rate", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    dec_idx = np.arange(1, len(raw_metrics["deciles"]) + 1)
    width = 0.36
    raw_err = [float(r["diff_pp"]) for r in raw_metrics["deciles"]]
    cal_err = [float(r["diff_pp"]) for r in cal_metrics["deciles"]]
    ax2.bar(dec_idx - width / 2, raw_err, width=width, color="#95a5a6", label="Raw Test XGB")
    ax2.bar(dec_idx + width / 2, cal_err, width=width, color="#2b7bba", label="Frozen Isotonic")
    ax2.axhline(0.0, color="#111111", linewidth=1.0)
    ax2.set_xticks(dec_idx)
    ax2.set_title("Held-Out Decile Calibration Error (Actual - Pred)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Predicted Risk Decile (1 = Lowest, 10 = Highest)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Calibration Error (pp)", fontsize=10, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="best", frameon=True, fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_test_zones(
    cal_probs: np.ndarray,
    policy_eval: dict[str, Any],
    t_low: float,
    t_high: float,
    out_path: Path = DEFAULT_PLOT_ZONES,
) -> Path:
    fig, ax = plt.subplots(figsize=(11.2, 5.8), facecolor="white")
    clip_hi = 0.55
    clipped = np.clip(cal_probs, 0.0, clip_hi)
    bins = np.linspace(0.0, clip_hi, 56)

    for mask, color, label in [
        (cal_probs < t_low, "#2ca02c", "Approve"),
        ((cal_probs >= t_low) & (cal_probs < t_high), "#ff9f1c", "Manual Review"),
        (cal_probs >= t_high, "#d62728", "Reject"),
    ]:
        ax.hist(clipped[mask], bins=bins, color=color, alpha=0.72, label=label)

    ax.axvline(t_low, color="#196f3d", linestyle="--", linewidth=2.0)
    ax.axvline(t_high, color="#922b21", linestyle="--", linewidth=2.0)

    zones = policy_eval["zones"]
    y_top = ax.get_ylim()[1]
    callout_specs = [
        (t_low * 0.50, y_top * 0.78, f"APPROVE (< {t_low:.3f})\n{zones['approve']['share']:.1%} of apps\nDefault: {zones['approve']['default_rate']:.2%}", "#196f3d", "#e9f7ef"),
        ((t_low + t_high) * 0.50, y_top * 0.58, f"REVIEW [{t_low:.3f}, {t_high:.3f})\n{zones['review']['share']:.1%} of apps\nDefault: {zones['review']['default_rate']:.2%}", "#b76e00", "#fef5e7"),
        (min(clip_hi - 0.11, max(t_high + 0.12, 0.41)), y_top * 0.38, f"REJECT (>= {t_high:.3f})\n{zones['reject']['share']:.1%} of apps\nDefault: {zones['reject']['default_rate']:.2%}", "#922b21", "#fdedec"),
    ]
    for x_pos, y_pos, txt, edge_c, fill_c in callout_specs:
        ax.text(
            x_pos,
            y_pos,
            txt,
            ha="center",
            va="center",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": fill_c, "edgecolor": edge_c, "alpha": 0.92},
        )

    ax.set_title("Held-Out Test Calibrated Risk Distribution & Frozen 3-Zone Policy", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Calibrated Default Probability (clipped at 0.55 for display)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Held-Out Applicant Count", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_once(
    *,
    features_test_path: Path = DEFAULT_FEATURES_TEST_PATH,
    frozen_hashes_path: Path = DEFAULT_FROZEN_HASHES_PATH,
    lock_path: Path = DEFAULT_TEST_LOCK_PATH,
    results_out_path: Path = DEFAULT_TEST_RESULTS_PATH,
    tuned_summary_path: Path = DEFAULT_XGB_TUNED_SUMMARY_PATH,
    plot_roc_pr_path: Path = DEFAULT_PLOT_ROC_PR,
    plot_cal_path: Path = DEFAULT_PLOT_CAL,
    plot_zones_path: Path = DEFAULT_PLOT_ZONES,
    n_bootstrap: int = N_BOOTSTRAP,
    path_overrides: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Run the ONE-TIME held-out evaluation under strict lock & frozen hash guards."""
    if lock_path.exists():
        raise RuntimeError(
            f"Refusing to run held-out evaluation: lock file already exists at {lock_path}. "
            "The held-out test set may only be evaluated once."
        )

    frozen_payload = verify_frozen_hashes(frozen_hashes_path, path_overrides=path_overrides)
    artifacts = frozen_payload["artifacts"]

    def _artifact_path(key: str) -> Path:
        if path_overrides and key in path_overrides:
            return path_overrides[key]
        return Path(artifacts[key]["path"])

    with open(_artifact_path("final_model_meta"), encoding="utf-8") as f:
        final_meta = json.load(f)
    categories_map = load_categories(_artifact_path("categories"))
    calibrator = joblib.load(_artifact_path("calibrator_isotonic"))
    thresholds_payload = load_policy_thresholds(_artifact_path("policy_thresholds"))

    t_low = float(thresholds_payload["t_low"])
    t_high = float(thresholds_payload["t_high"])
    cost_cfg = dict(thresholds_payload["costs"])
    p_star = theoretical_single_cutoff(cost_cfg)

    with open(tuned_summary_path, encoding="utf-8") as f:
        cv_summary = json.load(f)
    cv_roc_mean = float(cv_summary["cv_roc_auc_mean"])
    cv_roc_std = float(cv_summary["cv_roc_auc_std"])
    cv_pr_mean = float(cv_summary["cv_pr_auc_mean"])

    t_start = time.perf_counter()
    test_data_read = False
    n_test_rows: int | None = None
    try:
        print("=== Day 11 Step 3: ONE-TIME HELD-OUT TEST EVALUATION ===", flush=True)
        X_test, y_test = _load_test_matrix_strict(
            features_test_path,
            list(final_meta["feature_names"]),
        )
        test_data_read = True
        n_test_rows = int(len(y_test))
        rss_mb = _get_peak_rss_mb()
        rss_str = f"{rss_mb:.1f} MB" if rss_mb is not None else "n/a"
        print(
            f"Loaded held-out test X={X_test.shape}, test_default_rate={y_test.mean():.6f}, "
            f"RSS={rss_str}",
            flush=True,
        )

        # Secondary comparison models (scored in the same single run; NOT selected)
        secondary_results: dict[str, Any] = {}
        curves_for_plot: dict[str, np.ndarray] = {}

        if "logreg_final" in artifacts:
            lr_pipe = joblib.load(_artifact_path("logreg_final"))
            lr_probs = np.asarray(lr_pipe.predict_proba(X_test)[:, 1], dtype=np.float64)
            secondary_results["logistic_regression_full"] = {
                "status": "evaluated",
                "roc_auc": float(roc_auc_score(y_test, lr_probs)),
                "pr_auc": float(average_precision_score(y_test, lr_probs)),
                "mean_pred": float(lr_probs.mean()),
            }
            curves_for_plot["Logistic Regression + all"] = lr_probs
            del lr_pipe
            gc.collect()
        else:
            secondary_results["logistic_regression_full"] = {"status": "not evaluated"}

        if "mlp_final" in artifacts and "mlp_final_preprocessor" in artifacts:
            configure_torch_threads(leave_free_cores=1)
            prep_payload = joblib.load(_artifact_path("mlp_final_preprocessor"))
            ckpt = torch.load(_artifact_path("mlp_final"), map_location="cpu", weights_only=True)
            num_prep = prep_payload["num_preprocessor"]
            mlp_num_cols = list(prep_payload["num_cols"])
            mlp_cat_cols = list(prep_payload["cat_cols"])
            mlp_cats_map = prep_payload["categories_map"]

            X_num_arr = num_prep.transform(X_test[mlp_num_cols])
            X_cat_arr, _ = encode_categoricals_with_vocab(X_test[mlp_cat_cols], mlp_cats_map)
            mlp_model = TabularRiskMLP(
                num_numeric_features=int(ckpt["num_numeric_features"]),
                cat_cardinalities=[int(c) for c in ckpt["cat_cardinalities"]],
                hidden_dims=tuple(int(h) for h in ckpt["hidden_dims"]),
                dropouts=tuple(float(d) for d in ckpt["dropouts"]),
            )
            mlp_model.load_state_dict(ckpt["state_dict"])
            mlp_probs = _predict_in_batches(mlp_model, X_num_arr, X_cat_arr)
            secondary_results["pytorch_mlp"] = {
                "status": "evaluated",
                "roc_auc": float(roc_auc_score(y_test, mlp_probs)),
                "pr_auc": float(average_precision_score(y_test, mlp_probs)),
                "mean_pred": float(mlp_probs.mean()),
            }
            curves_for_plot["PyTorch MLP"] = mlp_probs
            del X_num_arr, X_cat_arr, mlp_model, ckpt, prep_payload
            gc.collect()
        else:
            secondary_results["pytorch_mlp"] = {"status": "not evaluated"}

        # Official XGBoost model with saved training category vocabularies (unseen -> NaN)
        apply_categories(X_test, categories_map, inplace=True)
        booster = xgb.Booster()
        booster.load_model(_artifact_path("xgb_final"))
        dm_test = xgb.DMatrix(X_test, enable_categorical=True)
        raw_probs = np.asarray(booster.predict(dm_test), dtype=np.float64)
        del X_test, dm_test, booster
        gc.collect()

        if not np.all(np.isfinite(raw_probs)) or np.any(raw_probs < 0.0) or np.any(raw_probs > 1.0):
            raise AssertionError("Official raw test predictions are non-finite or outside [0, 1].")

        cal_probs = np.clip(np.asarray(calibrator.predict(raw_probs), dtype=np.float64), 0.0, 1.0)
        if not np.all(np.isfinite(cal_probs)):
            raise AssertionError("Calibrated test predictions contain NaN or inf.")

        curves_with_official = {"XGBoost (tuned)": raw_probs, **curves_for_plot}

        raw_eval = evaluate_probability_metrics(y_test, raw_probs)
        cal_eval = evaluate_probability_metrics(
            y_test,
            cal_probs,
            raw_roc_auc=float(raw_eval["roc_auc"]),
            raw_pr_auc=float(raw_eval["pr_auc"]),
        )
        test_default_rate = float(y_test.mean())

        raw_topk = compute_topk_capture_lift(y_test, raw_probs, (0.10, 0.20))
        cal_topk = compute_topk_capture_lift(y_test, cal_probs, (0.10, 0.20))

        policy_eval = evaluate_policy_cost(y_test, cal_probs, t_low, t_high, cost_cfg)
        no_review_cfg = {**cost_cfg, "review_capacity": 0.0}
        base_approve_all = evaluate_policy_cost(y_test, cal_probs, 1.0 + 1e-6, 1.0 + 1e-6, no_review_cfg)
        base_reject_all = evaluate_policy_cost(y_test, cal_probs, 0.0, 0.0, no_review_cfg)
        base_single_theo = evaluate_policy_cost(y_test, cal_probs, p_star, p_star, no_review_cfg)

        cutoff_theo_cls = compute_binary_cutoff_metrics(
            y_test,
            cal_probs,
            p_star,
            name="single_theoretical_cutoff_p_star_1_6",
        )
        cutoff_reject_cls = compute_binary_cutoff_metrics(
            y_test,
            cal_probs,
            t_high,
            name="frozen_reject_boundary_t_high",
        )

        print(f"Running {n_bootstrap}-resample stratified bootstrap on test set (SEED={SEED})...", flush=True)
        bootstrap_ci = stratified_bootstrap_test_metrics(
            y_test,
            raw_probs,
            cal_probs,
            t_low,
            t_high,
            cost_cfg,
            n_bootstrap=n_bootstrap,
            seed=SEED,
        )

        test_roc = float(raw_eval["roc_auc"])
        diff_vs_cv = test_roc - cv_roc_mean
        diff_in_cv_stds = diff_vs_cv / cv_roc_std if cv_roc_std > 0 else 0.0
        cv_oof_ci = frozen_payload.get("cv_oof_roc_auc_bootstrap_95")
        in_cv_bootstrap_ci = (
            bool(float(cv_oof_ci["ci_95_low"]) <= test_roc <= float(cv_oof_ci["ci_95_high"]))
            if cv_oof_ci
            else None
        )
        test_roc_ci = bootstrap_ci["raw_roc_auc"]
        cv_mean_in_test_ci = bool(float(test_roc_ci["ci_95_low"]) <= cv_roc_mean <= float(test_roc_ci["ci_95_high"]))

        zones = policy_eval["zones"]
        app_rate = float(zones["approve"]["default_rate"] or 0.0)
        rev_rate = float(zones["review"]["default_rate"] or 0.0)
        rej_rate = float(zones["reject"]["default_rate"] or 0.0)
        zone_order_ok = bool(app_rate < rev_rate < rej_rate)

        red_flags = {
            "roc_auc_above_082_leakage": bool(test_roc > 0.82),
            "roc_auc_below_076_generalization": bool(test_roc < 0.76),
            "within_plus_minus_001_of_0786": bool(abs(test_roc - 0.7861) <= 0.01),
            "calibration_error_materially_larger_than_cv": bool(
                float(cal_eval["ece_equal_width"]) > 0.005 or float(cal_eval["max_decile_error"]) > 0.02
            ),
            "zone_default_rates_ordered_correctly": zone_order_ok,
            "any_red_flag_triggered": bool(
                test_roc > 0.82
                or test_roc < 0.76
                or float(cal_eval["ece_equal_width"]) > 0.005
                or float(cal_eval["max_decile_error"]) > 0.02
                or not zone_order_ok
            ),
        }

        _plot_test_roc_pr(y_test, curves_with_official, out_path=plot_roc_pr_path)
        _plot_test_calibration(raw_eval, cal_eval, out_path=plot_cal_path)
        _plot_test_zones(cal_probs, policy_eval, t_low, t_high, out_path=plot_zones_path)

        # Re-verify every frozen artifact remained untouched throughout evaluation
        verify_frozen_hashes(frozen_hashes_path, path_overrides=path_overrides)

        results_payload: dict[str, Any] = {
            "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "one_time_evaluation_confirmed": True,
            "hashes_verified_before_and_after": True,
            "seed": SEED,
            "n_test_rows": n_test_rows,
            "test_default_rate": test_default_rate,
            "pr_auc_random_baseline": test_default_rate,
            "official_model": {
                "name": "xgboost_tuned_final",
                "n_estimators": int(final_meta["n_estimators"]),
                "raw": {
                    **raw_eval,
                    "pr_auc_lift": float(raw_eval["pr_auc"]) / test_default_rate,
                    "top_k": raw_topk,
                },
                "calibrated": {
                    **cal_eval,
                    "pr_auc_lift": float(cal_eval["pr_auc"]) / test_default_rate,
                    "top_k": cal_topk,
                },
            },
            "frozen_policy_evaluation": {
                "thresholds": {"t_low": t_low, "t_high": t_high, "theoretical_p_star": p_star},
                "costs": cost_cfg,
                "three_zone": policy_eval,
                "baselines": {
                    "approve_everyone": {
                        "per_applicant_cost": float(base_approve_all["per_applicant_cost"]),
                        "total_cost": float(base_approve_all["total_cost"]),
                    },
                    "reject_everyone": {
                        "per_applicant_cost": float(base_reject_all["per_applicant_cost"]),
                        "total_cost": float(base_reject_all["total_cost"]),
                    },
                    "single_theoretical_cutoff_1_6": {
                        "cutoff": float(p_star),
                        "per_applicant_cost": float(base_single_theo["per_applicant_cost"]),
                        "total_cost": float(base_single_theo["total_cost"]),
                        "reject_share": float(base_single_theo["zones"]["reject"]["share"]),
                    },
                },
                "classification_at_cutoffs": {
                    "theoretical_p_star": cutoff_theo_cls,
                    "reject_boundary_t_high": cutoff_reject_cls,
                },
            },
            "bootstrap_95_ci": bootstrap_ci,
            "cv_vs_test": {
                "cv_roc_auc_mean": cv_roc_mean,
                "cv_roc_auc_std": cv_roc_std,
                "cv_pr_auc_mean": cv_pr_mean,
                "test_raw_roc_auc": test_roc,
                "test_cal_roc_auc": float(cal_eval["roc_auc"]),
                "test_raw_pr_auc": float(raw_eval["pr_auc"]),
                "test_cal_pr_auc": float(cal_eval["pr_auc"]),
                "roc_auc_diff_raw_minus_cv": float(diff_vs_cv),
                "diff_in_cv_stds": float(diff_in_cv_stds),
                "cv_oof_95_bootstrap_ci": cv_oof_ci,
                "test_inside_cv_oof_95_bootstrap_ci": in_cv_bootstrap_ci,
                "cv_mean_inside_test_95_bootstrap_ci": cv_mean_in_test_ci,
            },
            "secondary_models": secondary_results,
            "red_flags": red_flags,
            "plots": {
                "roc_pr": str(plot_roc_pr_path),
                "calibration": str(plot_cal_path),
                "zones": str(plot_zones_path),
            },
            "runtime_seconds": round(float(time.perf_counter() - t_start), 2),
            "peak_rss_mb": _get_peak_rss_mb(),
        }

        results_out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_out_path, "w", encoding="utf-8") as f:
            json.dump(results_payload, f, indent=2)

        _write_lock_file(
            lock_path,
            status="SUCCESS",
            n_test_rows=n_test_rows,
            hashes_verified_post_eval=True,
        )
        return results_payload
    except Exception as exc:
        if test_data_read and not lock_path.exists():
            _write_lock_file(
                lock_path,
                status="CRASHED_AFTER_READ",
                n_test_rows=n_test_rows,
                hashes_verified_post_eval=False,
                error=repr(exc),
            )
        raise


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze artifacts and run single Day 11 held-out evaluation.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true", help="Hash frozen artifacts and write test protocol.")
    group.add_argument("--evaluate-once", action="store_true", help="Evaluate locked held-out test set exactly once.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.freeze:
        freeze_artifacts()
        return 0
    if args.evaluate_once:
        try:
            res = evaluate_once()
        except RuntimeError as exc:
            print(f"ERROR: {exc}", flush=True)
            return 1

        raw = res["official_model"]["raw"]
        cal = res["official_model"]["calibrated"]
        ci = res["bootstrap_95_ci"]
        pol = res["frozen_policy_evaluation"]
        cv_cmp = res["cv_vs_test"]
        zones = pol["three_zone"]["zones"]

        print("\n=== Held-Out Test Summary (n={:,}, default_rate={:.6f}) ===".format(res["n_test_rows"], res["test_default_rate"]))
        print(
            f"Raw XGB    : ROC-AUC={raw['roc_auc']:.4f} [95% CI {ci['raw_roc_auc']['ci_95_low']:.4f}, {ci['raw_roc_auc']['ci_95_high']:.4f}] "
            f"| PR-AUC={raw['pr_auc']:.4f} ({raw['pr_auc_lift']:.2f}x) [95% CI {ci['raw_pr_auc']['ci_95_low']:.4f}, {ci['raw_pr_auc']['ci_95_high']:.4f}] "
            f"| Brier={raw['brier_score']:.6f} | ECE_ew={raw['ece_equal_width']:.5f}"
        )
        print(
            f"Calibrated : ROC-AUC={cal['roc_auc']:.4f} | PR-AUC={cal['pr_auc']:.4f} "
            f"| Brier={cal['brier_score']:.6f} [95% CI {ci['cal_brier']['ci_95_low']:.6f}, {ci['cal_brier']['ci_95_high']:.6f}] "
            f"| ECE_ew={cal['ece_equal_width']:.5f} | ECE_ef={cal['ece_equal_freq']:.5f} | MaxDec={cal['max_decile_error']*100:.2f}pp"
        )
        print(
            f"Top-10% Cap: Raw={raw['top_k']['top_10pct']['capture_rate']:.2%} (lift={raw['top_k']['top_10pct']['lift']:.2f}x) | "
            f"Cal={cal['top_k']['top_10pct']['capture_rate']:.2%} (lift={cal['top_k']['top_10pct']['lift']:.2f}x)"
        )
        print(
            f"Top-20% Cap: Raw={raw['top_k']['top_20pct']['capture_rate']:.2%} (lift={raw['top_k']['top_20pct']['lift']:.2f}x) | "
            f"Cal={cal['top_k']['top_20pct']['capture_rate']:.2%} (lift={cal['top_k']['top_20pct']['lift']:.2f}x)"
        )
        print(
            f"Policy Zones: Approve={zones['approve']['share']:.2%} (def={zones['approve']['default_rate']:.2%}) | "
            f"Review={zones['review']['share']:.2%} (def={zones['review']['default_rate']:.2%}) | "
            f"Reject={zones['reject']['share']:.2%} (def={zones['reject']['default_rate']:.2%})"
        )
        print(
            f"Policy Cost : 3-Zone={pol['three_zone']['per_applicant_cost']:.5f} "
            f"[95% CI {ci['policy_cost_per_app']['ci_95_low']:.5f}, {ci['policy_cost_per_app']['ci_95_high']:.5f}] "
            f"| ApproveAll={pol['baselines']['approve_everyone']['per_applicant_cost']:.5f} "
            f"| Single(1/6)={pol['baselines']['single_theoretical_cutoff_1_6']['per_applicant_cost']:.5f}"
        )
        print(
            f"CV vs Test  : diff={cv_cmp['roc_auc_diff_raw_minus_cv']:+.4f} ({cv_cmp['diff_in_cv_stds']:+.2f} CV stds) | "
            f"in_cv_boot_CI={cv_cmp['test_inside_cv_oof_95_bootstrap_ci']}"
        )
        print(f"Secondary   : {res['secondary_models']}")
        print(f"Red Flags   : {res['red_flags']}")
        print(f"Runtime/RSS : {res['runtime_seconds']:.1f}s | {res['peak_rss_mb']:.1f} MB")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
