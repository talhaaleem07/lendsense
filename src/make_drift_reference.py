"""Offline generator for aggregate PSI drift reference bins (Day 24).

Reads ONLY the training feature matrix (`data/features_train.parquet`, column subset
matching the mapped demo inputs + derived ratios) and out-of-fold calibrated scores
(`models/oof_xgb_calibrated.npy`). Never reads test parquet files and writes strictly
aggregate quantile bin edges and proportions (zero applicant rows or IDs).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_FEATURES_PATH = PROJECT_ROOT / "data" / "features_train.parquet"
OOF_SCORES_PATH = PROJECT_ROOT / "models" / "oof_xgb_calibrated.npy"
THRESHOLDS_PATH = PROJECT_ROOT / "models" / "policy_thresholds.json"
MODELS_DRIFT_PATH = PROJECT_ROOT / "models" / "drift_reference.json"
ARTIFACTS_DRIFT_PATH = PROJECT_ROOT / "artifacts" / "drift_reference.json"
ARTIFACTS_MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "manifest.json"

MONITORED_FEATURES: tuple[str, ...] = (
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "CC_UTILIZATION_MEAN_12M",
    "INS_LATE_SHARE_365D",
    "PA_N_REFUSED",
    "BU_BUREAU_LOANS",
    "BU_N_ACTIVE",
    "AMT_CREDIT",
    "AMT_INCOME_TOTAL",
    "AMT_ANNUITY",
    "DAYS_EMPLOYED",
    "CREDIT_INCOME",
    "ANNUITY_INCOME",
    "TERM",
    "BU_ACTIVE_RATIO",
)


def compute_quantile_bins(values: np.ndarray, *, n_bins: int = 10) -> dict[str, Any]:
    """Compute de-duplicated quantile bin edges on finite values + trailing missing bin."""
    total_n = int(values.shape[0])
    finite_mask = np.isfinite(values)
    finite_vals = values[finite_mask].astype(np.float64)
    missing_count = int(total_n - finite_vals.shape[0])

    if finite_vals.shape[0] == 0:
        return {"edges": [0.0, 1.0], "proportions": [0.0, 1.0], "n": total_n, "missing_count": missing_count}

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    raw_edges = np.quantile(finite_vals, qs)
    edges = np.unique(raw_edges).tolist()
    if len(edges) < 2:
        v0 = float(edges[0])
        edges = [v0 - 1e-6, v0 + 1e-6]

    n_numeric = len(edges) - 1
    counts = np.zeros(n_numeric, dtype=np.int64)
    for idx in range(n_numeric):
        lo = edges[idx]
        hi = edges[idx + 1]
        if idx == n_numeric - 1:
            counts[idx] = int(np.sum((finite_vals >= lo) & (finite_vals <= hi)))
        elif idx == 0:
            counts[idx] = int(np.sum((finite_vals >= lo) & (finite_vals <= hi)))
        else:
            counts[idx] = int(np.sum((finite_vals > lo) & (finite_vals <= hi)))

    props = [round(float(c) / total_n, 8) for c in counts]
    props.append(round(float(missing_count) / total_n, 8))
    return {
        "edges": [float(e) for e in edges],
        "proportions": props,
        "n": total_n,
        "missing_count": missing_count,
    }


def generate_drift_reference() -> dict[str, Any]:
    if not TRAIN_FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Training features not found: {TRAIN_FEATURES_PATH}")
    if not OOF_SCORES_PATH.is_file():
        raise FileNotFoundError(f"OOF calibrated scores not found: {OOF_SCORES_PATH}")

    schema_names = set(pq.read_schema(TRAIN_FEATURES_PATH).names)
    cols_to_read = [c for c in MONITORED_FEATURES if c in schema_names]
    table = pq.read_table(TRAIN_FEATURES_PATH, columns=cols_to_read)
    n_rows = int(table.num_rows)

    oof_scores = np.load(OOF_SCORES_PATH).astype(np.float64)
    if oof_scores.shape[0] != n_rows:
        raise ValueError(f"Row mismatch: features_train={n_rows}, oof_scores={oof_scores.shape[0]}")

    thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    t_low = float(thresholds["t_low"])
    t_high = float(thresholds["t_high"])

    low_cnt = int(np.sum(oof_scores < t_low))
    med_cnt = int(np.sum((oof_scores >= t_low) & (oof_scores < t_high)))
    high_cnt = int(np.sum(oof_scores >= t_high))

    features_bins: dict[str, Any] = {}
    for col in cols_to_read:
        arr = table[col].to_numpy(zero_copy_only=False).astype(np.float64)
        features_bins[col] = compute_quantile_bins(arr, n_bins=10)

    payload: dict[str, Any] = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_train_file": TRAIN_FEATURES_PATH.name,
        "source_oof_file": OOF_SCORES_PATH.name,
        "n_reference_rows": n_rows,
        "policy_rule_id": "R-11.1",
        "psi_warn_threshold": 0.10,
        "psi_alert_threshold": 0.25,
        "zone_mix": {
            "low": round(low_cnt / n_rows, 8),
            "medium": round(med_cnt / n_rows, 8),
            "high": round(high_cnt / n_rows, 8),
        },
        "score": compute_quantile_bins(oof_scores, n_bins=10),
        "features": features_bins,
    }

    encoded = json.dumps(payload, indent=2) + "\n"
    MODELS_DRIFT_PATH.write_text(encoded, encoding="utf-8")
    ARTIFACTS_DRIFT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DRIFT_PATH.write_text(encoded, encoding="utf-8")

    sha256 = hashlib.sha256(ARTIFACTS_DRIFT_PATH.read_bytes()).hexdigest()
    size_bytes = ARTIFACTS_DRIFT_PATH.stat().st_size

    if ARTIFACTS_MANIFEST_PATH.is_file():
        manifest = json.loads(ARTIFACTS_MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest.setdefault("artifacts", {})["drift_reference"] = {
            "filename": "drift_reference.json",
            "relative_path": "artifacts/drift_reference.json",
            "size_bytes": size_bytes,
            "sha256": sha256,
            "optional": True,
        }
        ARTIFACTS_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Generated drift_reference.json: n_rows={n_rows}, features={len(features_bins)}, size={size_bytes} B, sha256={sha256[:16]}...")
    return payload


if __name__ == "__main__":
    generate_drift_reference()
