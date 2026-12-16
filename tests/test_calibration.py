"""Unit tests for Day 10 calibration and cost-based decision policy (synthetic data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.baseline import make_cv_folds
from src.calibration import (
    PlattCalibrator,
    check_monotonic_on_grid,
    compute_decile_calibration,
    compute_ece_equal_width,
    cross_validate_calibrator,
    make_isotonic_calibrator,
)
from src.policy import (
    apply_policy,
    find_optimal_thresholds,
    load_policy_thresholds,
    risk_band,
    save_policy_thresholds,
    theoretical_single_cutoff,
)


def test_isotonic_calibrator_is_monotone_and_bounded_in_0_1():
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.0, 1.0, size=500)
    y = (rng.uniform(0.0, 1.0, size=500) < (0.05 + 0.7 * raw ** 2)).astype(np.int64)

    iso = make_isotonic_calibrator().fit(raw, y)
    grid_res = check_monotonic_on_grid(iso, n_points=501)
    assert grid_res["is_monotone_non_decreasing"] is True
    assert grid_res["in_bounds_0_1"] is True
    assert grid_res["is_finite"] is True

    # Also check out-of-bounds extrapolation stays clipped in [0, 1]
    ext = iso.predict(np.array([-0.5, 0.0, 0.5, 1.0, 1.5]))
    assert np.all((ext >= 0.0) & (ext <= 1.0))
    assert np.all(np.diff(ext) >= -1e-12)


def test_cross_validated_calibration_never_fits_on_evaluation_fold(monkeypatch):
    rng = np.random.default_rng(42)
    n_rows = 200
    raw = rng.uniform(0.01, 0.99, size=n_rows)
    y = (rng.uniform(size=n_rows) < raw).astype(np.int64)
    # Encode positional index in raw via exact lookup so we can verify disjointness in fit()
    raw = np.arange(n_rows, dtype=np.float64) / n_rows
    fold_ids = make_cv_folds(raw.reshape(-1, 1), y, n_splits=5, seed=42)

    observed_fit_sizes: list[tuple[int, int]] = []
    fit_train_sets: list[set[int]] = []

    from sklearn.isotonic import IsotonicRegression

    orig_fit = IsotonicRegression.fit

    def spy_fit(self, X_in, y_in, *args, **kwargs):
        idx_recovered = set(np.round(np.asarray(X_in) * n_rows).astype(int).tolist())
        fit_train_sets.append(idx_recovered)
        observed_fit_sizes.append((len(X_in), len(y_in)))
        return orig_fit(self, X_in, y_in, *args, **kwargs)

    monkeypatch.setattr(IsotonicRegression, "fit", spy_fit)

    cal_oof, fold_stats = cross_validate_calibrator(raw, y, fold_ids, make_isotonic_calibrator)
    assert cal_oof.shape == (n_rows,)
    assert np.all(np.isfinite(cal_oof))
    assert len(fold_stats) == 5

    for k in range(5):
        val_set = set(np.flatnonzero(fold_ids == k).tolist())
        train_set = set(np.flatnonzero(fold_ids != k).tolist())
        assert fit_train_sets[k].isdisjoint(val_set)
        assert fit_train_sets[k] == train_set


def test_miscalibrated_synthetic_score_has_lower_ece_after_calibration():
    rng = np.random.default_rng(42)
    n_rows = 4000
    true_p = rng.beta(1.5, 8.0, size=n_rows)
    y = (rng.uniform(size=n_rows) < true_p).astype(np.int64)
    # Deliberately miscalibrated monotonic transform (squashed / overconfident)
    miscal_score = np.clip(true_p ** 0.55 * 1.4, 0.001, 0.999)
    fold_ids = make_cv_folds(miscal_score.reshape(-1, 1), y, n_splits=5, seed=42)

    raw_ece_ew, _ = compute_ece_equal_width(y, miscal_score)
    raw_ece_ef, _, _ = compute_decile_calibration(y, miscal_score)

    iso_cv, _ = cross_validate_calibrator(miscal_score, y, fold_ids, make_isotonic_calibrator)
    platt_cv, _ = cross_validate_calibrator(miscal_score, y, fold_ids, lambda: PlattCalibrator())

    iso_ece_ew, _ = compute_ece_equal_width(y, iso_cv)
    iso_ece_ef, _, _ = compute_decile_calibration(y, iso_cv)
    platt_ece_ew, _ = compute_ece_equal_width(y, platt_cv)

    assert iso_ece_ew < raw_ece_ew * 0.3
    assert iso_ece_ef < raw_ece_ef * 0.3
    assert platt_ece_ew < raw_ece_ew * 0.5


def test_apply_policy_boundaries_and_review_cap_on_synthetic_distribution():
    thresholds = (0.12, 0.35)
    boundary_probs = np.array([0.0, 0.119999, 0.12, 0.25, 0.349999, 0.35, 1.0])
    decisions = apply_policy(boundary_probs, thresholds)
    assert decisions.tolist() == ["approve", "approve", "review", "review", "review", "reject", "reject"]

    assert apply_policy(0.119, thresholds) == "approve"
    assert apply_policy(0.12, thresholds) == "review"
    assert apply_policy(0.35, thresholds) == "reject"

    bands = risk_band(boundary_probs, thresholds)
    assert bands.tolist() == ["low", "low", "medium", "medium", "medium", "high", "high"]
    assert risk_band(0.12, thresholds) == "medium"

    # Verify optimizer obeys review capacity cap on a synthetic calibrated distribution
    rng = np.random.default_rng(42)
    p = rng.beta(1.2, 7.0, size=2000)
    y = (rng.uniform(size=2000) < p).astype(np.int64)
    opt = find_optimal_thresholds(y, p, c_fn=5.0, c_fp=1.0, c_review=0.5, review_capacity=0.15, n_quantiles=101)
    assert opt["zones"]["review"]["share"] <= 0.15 + 1e-12  # type: ignore[index]
    assert 0.0 < float(opt["t_low"]) <= float(opt["t_high"]) < 1.0


def test_theoretical_single_cutoff_formula():
    assert np.isclose(theoretical_single_cutoff({"C_FN": 5.0, "C_FP": 1.0}), 1.0 / 6.0)
    assert np.isclose(theoretical_single_cutoff({"C_FN": 3.0, "C_FP": 1.0}), 1.0 / 4.0)
    assert np.isclose(theoretical_single_cutoff({"C_FN": 10.0, "C_FP": 2.0}), 2.0 / 12.0)


def test_policy_thresholds_json_round_trip(tmp_path: Path):
    payload = {
        "model_name": "xgboost_tuned",
        "calibrator_file": "calibrator_isotonic.joblib",
        "seed": 42,
        "date": "2026-12-16",
        "t_low": 0.1375,
        "t_high": 0.3319,
        "costs": {"C_FN": 5.0, "C_FP": 1.0, "C_REVIEW": 0.5, "review_capacity": 0.15},
        "risk_bands": {
            "low": {"lt": 0.1375, "action": "approve"},
            "medium": {"ge": 0.1375, "lt": 0.3319, "action": "review"},
            "high": {"ge": 0.3319, "action": "reject"},
        },
    }
    path = tmp_path / "policy_thresholds.json"
    save_policy_thresholds(payload, path)
    loaded = load_policy_thresholds(path)
    assert loaded == payload
    assert apply_policy(0.20, loaded) == "review"
    assert risk_band(0.20, loaded) == "medium"
