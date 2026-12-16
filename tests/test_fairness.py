"""Day 12 synthetic unit tests for fairness & proxy audit module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fairness import (
    ALLOWED_DATA_FILENAMES,
    DEFAULT_TRAIN_ONLY_PATHS,
    _fast_binned_roc_pr_auc,
    assign_age_band,
    compute_gap_summaries,
    compute_group_metrics,
    load_audit_columns,
    load_proxy_dataset,
    validate_train_only_path,
)
from src.policy import apply_policy


def test_group_metrics_match_hand_computed_values() -> None:
    # Two synthetic groups: A (10 rows) and B (8 rows); t_low=0.20, t_high=0.50
    y = np.array(
        [0, 0, 0, 0, 0, 0, 1, 0, 1, 1] + [0, 0, 0, 1, 0, 1, 0, 1],
        dtype=np.int64,
    )
    p = np.array(
        [0.05, 0.05, 0.10, 0.15, 0.15, 0.25, 0.30, 0.40, 0.60, 0.70]
        + [0.05, 0.10, 0.25, 0.25, 0.35, 0.40, 0.55, 0.75],
        dtype=np.float64,
    )
    grp = pd.Series(["A"] * 10 + ["B"] * 8)
    dec = apply_policy(p, (0.20, 0.50))
    cost_cfg = {"C_FN": 5.0, "C_FP": 1.0, "C_REVIEW": 0.5, "review_capacity": 0.15}

    res, boot = compute_group_metrics(
        y,
        p,
        dec,
        grp,
        p_raw=p,
        group_order=["A", "B"],
        cost_config=cost_cfg,
        min_group_size=5,
        n_bootstrap=40,
        seed=42,
    )

    # Hand counts for A (10 rows: y=1 has 3 rows [0.30(rev), 0.60(rej), 0.70(rej)], y=0 has 7 rows [5 app, 2 rev, 0 rej])
    m_a = res["A"]["metrics"]
    assert m_a["default_rate"] == pytest.approx(3 / 10)
    assert m_a["approval_rate"] == pytest.approx(5 / 10)
    assert m_a["review_rate"] == pytest.approx(3 / 10)
    assert m_a["reject_rate"] == pytest.approx(2 / 10)
    assert m_a["not_auto_approved_among_neg"] == pytest.approx(2 / 7)
    assert m_a["rejected_among_neg"] == pytest.approx(0 / 7)
    assert m_a["auto_approved_among_pos"] == pytest.approx(0 / 3)
    assert m_a["caught_among_pos"] == pytest.approx(3 / 3)
    assert m_a["reject_precision"] == pytest.approx(2 / 2)
    assert m_a["review_precision"] == pytest.approx(1 / 3)
    assert m_a["policy_cost_per_app"] == pytest.approx((5.0 * 0 + 0.5 * 3 + 1.0 * 0) / 10)
    assert m_a["roc_auc"] == pytest.approx(roc_auc_score(y[:10], p[:10]))
    assert m_a["pr_auc"] == pytest.approx(average_precision_score(y[:10], p[:10]))

    # Hand counts for B (8 rows: y=1 has 3 rows [0.25(rev), 0.40(rev), 0.75(rej)], y=0 has 5 rows [2 app, 2 rev, 1 rej])
    m_b = res["B"]["metrics"]
    assert m_b["default_rate"] == pytest.approx(3 / 8)
    assert m_b["approval_rate"] == pytest.approx(2 / 8)
    assert m_b["review_rate"] == pytest.approx(4 / 8)
    assert m_b["reject_rate"] == pytest.approx(2 / 8)
    assert m_b["not_auto_approved_among_neg"] == pytest.approx(3 / 5)
    assert m_b["rejected_among_neg"] == pytest.approx(1 / 5)
    assert m_b["caught_among_pos"] == pytest.approx(3 / 3)
    assert m_b["reject_precision"] == pytest.approx(1 / 2)
    assert m_b["review_precision"] == pytest.approx(2 / 4)
    assert m_b["policy_cost_per_app"] == pytest.approx((5.0 * 0 + 0.5 * 4 + 1.0 * 1) / 8)

    # Also verify exact agreement between _fast_binned_roc_pr_auc and sklearn on tied synthetic vector
    u_desc = np.unique(p)[::-1]
    u_asc = u_desc[::-1]
    b_desc = (len(u_desc) - 1) - np.searchsorted(u_asc, p, side="left")
    pos_h = np.bincount(b_desc[y == 1], minlength=len(u_desc))
    neg_h = np.bincount(b_desc[y == 0], minlength=len(u_desc))
    roc_f, pr_f = _fast_binned_roc_pr_auc(pos_h, neg_h)
    assert roc_f == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert pr_f == pytest.approx(average_precision_score(y, p), abs=1e-12)


def test_disparate_impact_and_gap_calculations() -> None:
    # Ref group A (12 rows: 9 approve -> 75.0%, caught=1/2=50%, blocked_neg=2/10=20%)
    # Group B (8 rows: 4 approve -> 50.0%, caught=2/2=100%, blocked_neg=2/6=33.33%)
    y = np.array(
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1] + [0, 0, 0, 0, 0, 0, 1, 1],
        dtype=np.int64,
    )
    dec = np.array(
        ["approve"] * 8 + ["approve", "review", "review", "reject"]
        + ["approve"] * 4 + ["review", "reject", "review", "reject"]
    )
    p = np.where(dec == "approve", 0.05, np.where(dec == "review", 0.25, 0.55))
    grp = pd.Series(["A"] * 12 + ["B"] * 8)

    res, boot = compute_group_metrics(
        y, p, dec, grp, group_order=["A", "B"], min_group_size=5, n_bootstrap=30, seed=42
    )
    gaps = compute_gap_summaries(res, boot)
    assert gaps["reference_group"] == "A"
    assert gaps["reference_n"] == 12

    comp_b = gaps["comparisons"]["B"]
    assert comp_b["disparate_impact_ratio"]["point"] == pytest.approx((0.50 / 0.75))
    assert comp_b["demographic_parity_diff_pp"]["point"] == pytest.approx(-25.0)
    assert comp_b["equal_opportunity_recall_gap_pp"]["point"] == pytest.approx(50.0)
    assert comp_b["blocked_good_customers_gap_pp"]["point"] == pytest.approx((2 / 6 - 2 / 10) * 100.0)
    assert comp_b["rejected_good_customers_gap_pp"]["point"] == pytest.approx((1 / 6 - 0.0) * 100.0)


def test_assign_age_band_edges() -> None:
    ages = np.array([18.0, 29.99, 30.0, 39.99, 40.0, 49.99, 50.0, 59.99, 60.0, 75.5, -1.0, np.nan])
    bands = assign_age_band(ages).tolist()
    assert bands == [
        "under 30",
        "under 30",
        "30-39",
        "30-39",
        "40-49",
        "40-49",
        "50-59",
        "50-59",
        "60 and over",
        "60 and over",
        "missing",
        "missing",
    ]


def test_small_groups_are_flagged_and_suppressed() -> None:
    rng = np.random.default_rng(123)
    n_big = 40
    n_small = 12
    y = rng.binomial(1, 0.25, size=n_big + n_small).astype(np.int64)
    p = rng.uniform(0.05, 0.45, size=n_big + n_small)
    dec = apply_policy(p, (0.15, 0.35))
    grp = pd.Series(["LargeGroup"] * n_big + ["TinyGroup"] * n_small)

    res, boot = compute_group_metrics(
        y, p, dec, grp, min_group_size=25, n_bootstrap=20, seed=42
    )
    assert res["LargeGroup"]["too_small_to_read"] is False
    assert res["LargeGroup"]["metrics"] is not None
    assert "LargeGroup" in boot

    assert res["TinyGroup"]["too_small_to_read"] is True
    assert res["TinyGroup"]["n"] == n_small
    assert "too small to read" in res["TinyGroup"]["status"]
    assert res["TinyGroup"]["metrics"] is None
    assert res["TinyGroup"]["ci_95"] is None
    assert res["TinyGroup"]["calibration"] is None
    assert "TinyGroup" not in boot


def test_bootstrap_is_reproducible_with_same_seed() -> None:
    rng = np.random.default_rng(99)
    n = 120
    y = rng.binomial(1, 0.15, size=n).astype(np.int64)
    p = np.round(np.clip(0.08 + 0.22 * y + rng.normal(0.0, 0.08, size=n), 0.01, 0.90), 2)
    dec = apply_policy(p, (0.15, 0.35))
    grp = pd.Series(["G1"] * 70 + ["G2"] * 50)

    res1, b1 = compute_group_metrics(y, p, dec, grp, min_group_size=20, n_bootstrap=50, seed=42)
    res2, b2 = compute_group_metrics(y, p, dec, grp, min_group_size=20, n_bootstrap=50, seed=42)
    assert res1 == res2

    g1 = compute_gap_summaries(res1, b1)
    g2 = compute_gap_summaries(res2, b2)
    assert g1 == g2


def test_module_never_opens_any_test_path(tmp_path: Path) -> None:
    assert "features_train.parquet" in ALLOWED_DATA_FILENAMES
    assert all("test" not in p.name.lower() for p in DEFAULT_TRAIN_ONLY_PATHS)

    forbidden_paths = [
        Path("data/test.parquet"),
        Path("data/features_test.parquet"),
        tmp_path / "features_test.parquet",
        tmp_path / "some_test_file.parquet",
        tmp_path / "other.parquet",
    ]
    for bad in forbidden_paths:
        with pytest.raises(PermissionError):
            validate_train_only_path(bad)
        with pytest.raises(PermissionError):
            load_audit_columns(bad)
        with pytest.raises(PermissionError):
            load_proxy_dataset(bad)
