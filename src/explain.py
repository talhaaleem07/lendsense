"""Day 11 Step 4: Native XGBoost SHAP-style explanations (`pred_contribs=True`).

Computes per-applicant and global feature contributions strictly on training
distributions (`data/features_train.parquet`); held-out test parquets are
never opened or referenced. Synthetic explanation demos use training medians
and modes edited by hand (no real applicant rows or SK_ID_CURR).

Note on interpretation:
- Feature contributions are in log-odds (raw margin) of the RAW XGBoost model,
  NOT calibrated probabilities (`bias + sum(contribs) == raw_margin`).
- Explanations describe predictive associations learned by the model, NOT
  causal mechanisms.

Usage:
    python -m src.explain
"""

from __future__ import annotations

import argparse
import gc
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
import xgboost as xgb

from src.calibration import DEFAULT_CALIBRATOR_OUT_PATH
from src.features import DEFAULT_FEATURES_TRAIN_PATH, DROP_COLS, _get_peak_rss_mb
from src.final_model import DEFAULT_FINAL_META_PATH, DEFAULT_XGB_FINAL_PATH, verify_no_dropped_cols
from src.policy import DEFAULT_POLICY_THRESHOLDS_PATH, apply_policy, load_policy_thresholds, risk_band
from src.xgb_cv import (
    DEFAULT_CATEGORIES_OUT_PATH,
    SEED,
    apply_categories,
    load_categories,
    load_train_X_y,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SHAP_GLOBAL_JSON = PROJECT_ROOT / "models" / "shap_global.json"
DEFAULT_SHAP_GLOBAL_PLOT = PROJECT_ROOT / "reports" / "43_shap_global_top20.png"
DEFAULT_EXPLAIN_DEMO_MD = PROJECT_ROOT / "reports" / "explain_demo.md"

GLOBAL_SAMPLE_SIZE = 20000
GLOBAL_CHUNK_SIZE = 5000
ADDITIVITY_ATOL = 1e-4

FRIENDLY_FEATURE_NAMES: dict[str, str] = {
    "EXT_SOURCE_1": "External Risk Score 1",
    "EXT_SOURCE_2": "External Risk Score 2",
    "EXT_SOURCE_3": "External Risk Score 3",
    "CREDIT_INCOME": "Requested Credit / Annual Income Ratio",
    "ANNUITY_INCOME": "Annualized Payment / Income Ratio",
    "TERM": "Implied Loan Term (Credit / Annuity Months)",
    "AMT_CREDIT": "Requested Loan Amount",
    "AMT_ANNUITY": "Loan Monthly/Periodic Annuity",
    "AMT_GOODS_PRICE": "Financed Goods Price",
    "AMT_INCOME_TOTAL": "Declared Annual Income",
    "DAYS_EMPLOYED": "Employment Tenure (Days Before Application)",
    "DAYS_EMPLOYED_ANOM": "Pensioner / Unemployed Sentinel Flag",
    "DAYS_ID_PUBLISH": "Days Since ID Document Issued",
    "DAYS_REGISTRATION": "Days Since Registration Changed",
    "DAYS_LAST_PHONE_CHANGE": "Days Since Last Phone Change",
    "OWN_CAR_AGE": "Age of Applicant's Vehicle (Years)",
    "NAME_CONTRACT_TYPE": "Loan Contract Type (Cash vs. Revolving)",
    "OCCUPATION_TYPE": "Occupation Category",
    "ORGANIZATION_TYPE": "Employer Organization Sector",
    "NAME_INCOME_TYPE": "Primary Income Source",
    "FLAG_DOCUMENT_3": "Submitted Standard Document #3",
    "REGION_RATING_CLIENT_W_CITY": "Regional Socio-Economic Risk Rating (City)",
    "DEF_30_CNT_SOCIAL_CIRCLE": "30-Day Defaults in Social Circle",
    "BU_DEBT_TO_CREDIT": "Credit Bureau Active Debt / Credit Limit Ratio",
    "BU_ACTIVE_RATIO": "Share of Active Credit Bureau Accounts",
    "BU_DAYS_CREDIT_RECENT": "Most Recent Credit Bureau Application (Days)",
    "BU_DAYS_CREDIT_OLDEST": "Oldest Credit Bureau Account History (Days)",
    "BU_N_MICROLOANS": "Number of Prior Bureau Microloans",
    "BU_TOTAL_OVERDUE_AMT": "Total Overdue Amount Across Bureau Loans",
    "PA_REFUSED_RATIO": "Share of Refused Prior Applications",
    "PA_APPROVED_RATIO": "Share of Approved Prior Applications",
    "PA_CREDIT_TO_APP_MEAN": "Mean Approved Credit / Requested Ratio (Prior Apps)",
    "INS_DPD_MEAN_365D": "Mean Installment Days Past Due (Last 365 Days)",
    "INS_LATE_SHARE_365D": "Share of Late Installments (Last 365 Days)",
    "INS_SHARE_LATE": "Lifetime Share of Late Installments",
    "POS_SK_DPD_DEF_MEAN": "Mean Defaulted POS Days Past Due",
    "POS_SHARE_DPD_12M": "Share of Delinquent POS Months (Last 12 Months)",
    "CC_UTILIZATION_MEAN_12M": "Mean Credit Card Utilization (Last 12 Months)",
    "CC_UTILIZATION_MEAN": "Lifetime Mean Credit Card Utilization",
    "CC_UTILIZATION_MAX": "Peak Historical Credit Card Utilization",
    "CC_DRAWINGS_ATM_MEAN": "Mean Credit Card ATM Cash Drawings",
    "CC_ATM_SHARE_MEAN": "Share of Credit Card Drawings via ATM",
    "CC_BALANCE_MEAN": "Mean Revolving Credit Card Balance",
    "CC_PAY_MIN_RATIO_MEAN": "Mean Credit Card Payment / Minimum Due Ratio",
}


def get_friendly_name(feature_name: str) -> str:
    """Return human-readable label for a feature, falling back to column name."""
    return FRIENDLY_FEATURE_NAMES.get(feature_name, feature_name)


def _as_booster(model: xgb.Booster | xgb.XGBClassifier) -> xgb.Booster:
    if isinstance(model, xgb.Booster):
        return model
    if hasattr(model, "get_booster"):
        return model.get_booster()
    raise TypeError(f"Expected xgb.Booster or xgb.XGBClassifier, got {type(model).__name__}")


def _to_python_scalar(val: Any) -> Any:
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)) or pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val)


def _align_row_for_model(row_df: pd.DataFrame, booster: xgb.Booster) -> pd.DataFrame:
    if len(row_df) != 1:
        raise ValueError(f"explain_applicant() expects exactly 1 row, got {len(row_df)}.")
    verify_no_dropped_cols(row_df)
    if booster.feature_names is not None:
        missing = [c for c in booster.feature_names if c not in row_df.columns]
        if missing:
            raise KeyError(f"row_df missing required model features: {missing[:10]}")
        return row_df[list(booster.feature_names)]
    return row_df


def explain_applicant(
    row_df: pd.DataFrame,
    model: xgb.Booster | xgb.XGBClassifier,
    *,
    top_k: int = 5,
    atol: float = ADDITIVITY_ATOL,
) -> list[dict[str, Any]]:
    """Return top_k signed raw log-odds feature contributions for a single applicant row."""
    booster = _as_booster(model)
    row_aligned = _align_row_for_model(row_df, booster)
    feat_names = list(row_aligned.columns)

    dm = xgb.DMatrix(row_aligned, enable_categorical=True)
    contribs_all = np.asarray(booster.predict(dm, pred_contribs=True), dtype=np.float64)
    margin = np.asarray(booster.predict(dm, output_margin=True), dtype=np.float64)

    if contribs_all.shape != (1, len(feat_names) + 1):
        raise AssertionError(f"Unexpected pred_contribs shape {contribs_all.shape}")

    sum_plus_bias = float(contribs_all[0].sum())
    raw_margin = float(margin[0])
    if abs(sum_plus_bias - raw_margin) > atol:
        raise AssertionError(
            f"SHAP additivity check failed: sum={sum_plus_bias:.8f} vs margin={raw_margin:.8f} (atol={atol})"
        )

    feat_contribs = contribs_all[0, :-1]
    order = np.argsort(-np.abs(feat_contribs), kind="mergesort")

    top_items: list[dict[str, Any]] = []
    for idx in order[:top_k]:
        col = feat_names[int(idx)]
        val = _to_python_scalar(row_aligned.iloc[0, int(idx)])
        contrib = float(feat_contribs[int(idx)])
        direction = "raises risk" if contrib > 0.0 else ("lowers risk" if contrib < 0.0 else "neutral")
        top_items.append({
            "feature": col,
            "friendly_name": get_friendly_name(col),
            "value": val,
            "contribution": contrib,
            "abs_contribution": float(abs(contrib)),
            "direction": direction,
        })
    return top_items


def explain_applicant_with_summary(
    row_df: pd.DataFrame,
    model: xgb.Booster | xgb.XGBClassifier,
    *,
    calibrator: Any | None = None,
    thresholds: dict[str, Any] | None = None,
    top_k: int = 5,
    atol: float = ADDITIVITY_ATOL,
) -> dict[str, Any]:
    """Compute top-k log-odds explanations plus additivity check and policy outcome."""
    booster = _as_booster(model)
    row_aligned = _align_row_for_model(row_df, booster)
    dm = xgb.DMatrix(row_aligned, enable_categorical=True)

    contribs_all = np.asarray(booster.predict(dm, pred_contribs=True), dtype=np.float64)
    margin = float(np.asarray(booster.predict(dm, output_margin=True), dtype=np.float64)[0])
    raw_prob = float(np.asarray(booster.predict(dm), dtype=np.float64)[0])
    bias = float(contribs_all[0, -1])
    sum_plus_bias = float(contribs_all[0].sum())
    add_err = float(abs(sum_plus_bias - margin))
    if add_err > atol:
        raise AssertionError(f"SHAP additivity error {add_err:.8f} exceeds tolerance {atol}")

    top_features = explain_applicant(row_aligned, booster, top_k=top_k, atol=atol)
    summary: dict[str, Any] = {
        "base_log_odds": bias,
        "sum_contribs_plus_bias": sum_plus_bias,
        "raw_margin": margin,
        "additivity_abs_error": add_err,
        "raw_prob": raw_prob,
        "top_features": top_features,
    }
    if calibrator is not None:
        p_cal = float(np.clip(calibrator.predict(np.array([raw_prob], dtype=np.float64))[0], 0.0, 1.0))
        summary["calibrated_prob"] = p_cal
        if thresholds is not None:
            summary["decision"] = str(apply_policy(p_cal, thresholds))
            summary["risk_band"] = str(risk_band(p_cal, thresholds))
    return summary


def compute_global_shap(
    X_sample: pd.DataFrame,
    booster: xgb.Booster,
    *,
    chunk_size: int = GLOBAL_CHUNK_SIZE,
    top_n: int = 20,
    atol: float = ADDITIVITY_ATOL,
) -> dict[str, Any]:
    """Compute mean(|SHAP|) over a seeded training subsample with additivity checks."""
    verify_no_dropped_cols(X_sample)
    feat_names = list(booster.feature_names) if booster.feature_names is not None else list(X_sample.columns)
    X_aligned = X_sample[feat_names]
    n_rows = len(X_aligned)
    n_feats = len(feat_names)

    sum_abs = np.zeros(n_feats, dtype=np.float64)
    sum_signed = np.zeros(n_feats, dtype=np.float64)
    bias_vals: list[float] = []
    max_add_err = 0.0

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        dm = xgb.DMatrix(X_aligned.iloc[start:end], enable_categorical=True)
        contribs = np.asarray(booster.predict(dm, pred_contribs=True), dtype=np.float64)
        margins = np.asarray(booster.predict(dm, output_margin=True), dtype=np.float64)
        err = float(np.max(np.abs(contribs.sum(axis=1) - margins)))
        max_add_err = max(max_add_err, err)
        if err > atol:
            raise AssertionError(f"Global SHAP additivity failure in chunk [{start}:{end}]: err={err:.8f}")

        feat_c = contribs[:, :-1]
        sum_abs += np.abs(feat_c).sum(axis=0)
        sum_signed += feat_c.sum(axis=0)
        bias_vals.append(float(contribs[:, -1].mean()))
        del dm, contribs, margins, feat_c

    mean_abs = sum_abs / n_rows
    mean_signed = sum_signed / n_rows
    total_abs_sum = float(mean_abs.sum())
    shares = mean_abs / total_abs_sum if total_abs_sum > 0 else np.zeros_like(mean_abs)

    order = np.argsort(-mean_abs, kind="mergesort")
    ranked: list[dict[str, Any]] = []
    for idx in order:
        col = feat_names[int(idx)]
        ranked.append({
            "feature": col,
            "friendly_name": get_friendly_name(col),
            "mean_abs_shap": float(mean_abs[int(idx)]),
            "mean_signed_shap": float(mean_signed[int(idx)]),
            "share_of_total_abs_shap": float(shares[int(idx)]),
        })

    return {
        "n_sample": int(n_rows),
        "base_log_odds": float(np.mean(bias_vals)) if bias_vals else 0.0,
        "max_additivity_abs_error": float(max_add_err),
        "contribution_units": "raw XGBoost log-odds (margin)",
        "top_20": ranked[:top_n],
        "all_features": ranked,
    }


def _plot_shap_global_top20(global_payload: dict[str, Any], out_path: Path = DEFAULT_SHAP_GLOBAL_PLOT) -> Path:
    top20 = list(reversed(global_payload["top_20"]))
    labels = [f"{r['feature']}" for r in top20]
    vals = [float(r["mean_abs_shap"]) for r in top20]
    shares = [float(r["share_of_total_abs_shap"]) * 100.0 for r in top20]

    fig, ax = plt.subplots(figsize=(10.8, 7.6), facecolor="white")
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color="#2b7bba", edgecolor="#1b4f72", height=0.72)

    for bar, val, sh in zip(bars, vals, shares):
        ax.text(
            val + max(vals) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f} ({sh:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0.0, max(vals) * 1.24)
    ax.set_title(
        f"Global Feature Importance by Mean |SHAP Contribution| (n={global_payload['n_sample']:,} Train Rows)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Mean Absolute Contribution in Raw Model Log-Odds (|phi|)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_synthetic_baseline_row(
    X_train: pd.DataFrame,
    categories_map: dict[str, list[str]],
) -> pd.DataFrame:
    """Create ONE synthetic median/mode profile strictly from aggregate training stats."""
    verify_no_dropped_cols(X_train)
    row_data: dict[str, Any] = {}
    cat_set = set(categories_map.keys())
    for col in X_train.columns:
        if col in cat_set:
            mode_vals = X_train[col].dropna().mode()
            val = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else np.nan
            row_data[col] = pd.Series([val], dtype="object")
        else:
            med = X_train[col].median(skipna=True)
            row_data[col] = pd.Series([np.float32(med if pd.notna(med) else np.nan)], dtype=np.float32)

    df_row = pd.concat(row_data, axis=1)
    apply_categories(df_row, categories_map, inplace=True)
    for col in df_row.columns:
        if col not in cat_set and df_row[col].dtype != np.float32:
            df_row[col] = df_row[col].astype(np.float32)
    return df_row


def _format_value(val: Any) -> str:
    if val is None:
        return "missing"
    if isinstance(val, float):
        if abs(val) >= 1000.0:
            return f"{val:,.1f}"
        return f"{val:.4f}"
    return str(val)


def write_explain_demo_markdown(
    demos: list[dict[str, Any]],
    out_path: Path = DEFAULT_EXPLAIN_DEMO_MD,
) -> Path:
    """Write synthetic per-applicant explanation walkthrough to reports/explain_demo.md."""
    lines = [
        "# LendSense — Day 11 Synthetic Applicant Explanation Demo",
        "",
        "> **Privacy & Interpretation Notice:** Every profile below is **100% synthetic** — built from 100%-train column medians and modes and then edited manually (zero real applicant rows or `SK_ID_CURR` identifiers). All feature contributions (`phi`) are expressed in **log-odds of the RAW XGBoost model** (`bias + sum(contribs) = raw_margin`, verified within `1e-4`), NOT calibrated probability space, and represent **statistical associations** learned by the model rather than causal reasons.",
        "",
    ]
    for item in demos:
        s = item["summary"]
        lines.extend([
            f"## {item['title']}",
            f"- **Profile Description:** {item['description']}",
            f"- **Raw Score (`margin` -> `p_raw`):** `{s['raw_margin']:+.4f}` log-odds (base `{s['base_log_odds']:+.4f}`) -> `{s['raw_prob']:.4%}`",
            f"- **Calibrated Probability & Decision:** **`{s['calibrated_prob']:.2%}`** | Risk Band: `{s['risk_band']}` | Policy Action: **`{s['decision']}`**",
            f"- **Additivity Check (`|sum(phi) + bias - margin|`):** `{s['additivity_abs_error']:.2e}` (`<= 1e-4`)",
            "",
            "| Rank | Feature | Friendly Meaning | Value | Log-Odds Contrib | Direction |",
            "| ---: | --- | --- | ---: | ---: | --- |",
        ])
        for rank, tf in enumerate(s["top_features"], start=1):
            lines.append(
                f"| {rank} | `{tf['feature']}` | {tf['friendly_name']} | `{_format_value(tf['value'])}` | "
                f"`{tf['contribution']:+.4f}` | {tf['direction']} |"
            )
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


def run_explanations(
    *,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    categories_path: Path = DEFAULT_CATEGORIES_OUT_PATH,
    xgb_model_path: Path = DEFAULT_XGB_FINAL_PATH,
    final_meta_path: Path = DEFAULT_FINAL_META_PATH,
    calibrator_path: Path = DEFAULT_CALIBRATOR_OUT_PATH,
    thresholds_path: Path = DEFAULT_POLICY_THRESHOLDS_PATH,
    shap_json_out: Path = DEFAULT_SHAP_GLOBAL_JSON,
    shap_plot_out: Path = DEFAULT_SHAP_GLOBAL_PLOT,
    demo_md_out: Path = DEFAULT_EXPLAIN_DEMO_MD,
    n_sample: int = GLOBAL_SAMPLE_SIZE,
) -> dict[str, Any]:
    """Compute global train SHAP importances and synthetic applicant explanations."""
    t_start = time.perf_counter()
    print("=== Day 11 Step 4: Native XGBoost SHAP Explanations (Train Data Only) ===", flush=True)
    with open(final_meta_path, encoding="utf-8") as f:
        final_meta = json.load(f)
    categories_map = load_categories(categories_path)
    calibrator = joblib.load(calibrator_path)
    thresholds = load_policy_thresholds(thresholds_path)

    booster = xgb.Booster()
    booster.load_model(xgb_model_path)

    X_train, _, _, _ = load_train_X_y(features_train_path)
    X_train = X_train[list(final_meta["feature_names"])]
    apply_categories(X_train, categories_map, inplace=True)

    # Synthetic baseline row from aggregate medians/modes BEFORE freeing X_train
    synth_base = build_synthetic_baseline_row(X_train, categories_map)

    rng = np.random.default_rng(SEED)
    sample_k = min(int(n_sample), len(X_train))
    sample_idx = np.sort(rng.choice(len(X_train), size=sample_k, replace=False))
    X_sample = X_train.iloc[sample_idx].copy()
    del X_train
    gc.collect()

    print(
        f"Computing pred_contribs on seeded n={sample_k:,} train rows (RSS={_get_peak_rss_mb():.1f} MB)...",
        flush=True,
    )
    global_shap = compute_global_shap(X_sample, booster)
    del X_sample
    gc.collect()

    global_shap["seed"] = SEED
    global_shap["runtime_seconds"] = round(float(time.perf_counter() - t_start), 2)
    shap_json_out.parent.mkdir(parents=True, exist_ok=True)
    with open(shap_json_out, "w", encoding="utf-8") as f:
        json.dump(global_shap, f, indent=2)
    _plot_shap_global_top20(global_shap, out_path=shap_plot_out)

    # Construct 3 strictly synthetic profiles (medians/modes + manual edits)
    synth_cc = synth_base.copy()
    cc_edits = {
        "CC_UTILIZATION_MEAN_12M": 0.92,
        "CC_UTILIZATION_MEAN": 0.88,
        "CC_UTILIZATION_MAX": 1.05,
        "CC_ATM_SHARE_MEAN": 0.55,
        "CC_DRAWINGS_ATM_MEAN": 15000.0,
        "CC_BALANCE_MEAN": 120000.0,
        "CC_PAY_MIN_RATIO_MEAN": 0.35,
    }
    for k, v in cc_edits.items():
        if k in synth_cc.columns:
            synth_cc[k] = np.float32(v)

    synth_late = synth_base.copy()
    late_edits = {
        "EXT_SOURCE_1": 0.18,
        "EXT_SOURCE_2": 0.18,
        "EXT_SOURCE_3": 0.19,
        "INS_DPD_MEAN_365D": 12.0,
        "INS_LATE_SHARE_365D": 0.60,
        "INS_SHARE_LATE": 0.45,
        "PA_REFUSED_RATIO": 0.67,
        "DAYS_EMPLOYED": -180.0,
    }
    for k, v in late_edits.items():
        if k in synth_late.columns:
            synth_late[k] = np.float32(v)

    demos = []
    for title, desc, row in [
        (
            "Case 1: Synthetic Typical Applicant (Train Medians & Modes)",
            "All numeric features set to training medians and all categoricals to training modes.",
            synth_base,
        ),
        (
            "Case 2: Synthetic High Credit Card Utilization & ATM Cash Drawings",
            "Typical profile edited with CC_UTILIZATION_MEAN_12M=0.92, CC_UTILIZATION_MAX=1.05, CC_ATM_SHARE_MEAN=0.55, CC_DRAWINGS_ATM_MEAN=15000, CC_BALANCE_MEAN=120000.",
            synth_cc,
        ),
        (
            "Case 3: Synthetic Late Installments & Weak External Risk Scores",
            "Typical profile edited with EXT_SOURCE_1/2/3 ~ 0.18-0.19, INS_DPD_MEAN_365D=12.0, INS_LATE_SHARE_365D=0.60, PA_REFUSED_RATIO=0.67, DAYS_EMPLOYED=-180.",
            synth_late,
        ),
    ]:
        summary = explain_applicant_with_summary(
            row,
            booster,
            calibrator=calibrator,
            thresholds=thresholds,
        )
        demos.append({"title": title, "description": desc, "summary": summary})

    write_explain_demo_markdown(demos, out_path=demo_md_out)

    print(f"Top 10 Global SHAP Features (max_additivity_err={global_shap['max_additivity_abs_error']:.2e}):")
    for rank, r in enumerate(global_shap["top_20"][:10], start=1):
        print(
            f"  {rank:2d}. {r['feature']:26s} ({r['friendly_name']}) | "
            f"mean|phi|={r['mean_abs_shap']:.5f} ({r['share_of_total_abs_shap']:.2%})"
        )
    print("\nSynthetic Explanation Demo Summary:")
    for d in demos:
        s = d["summary"]
        top1 = s["top_features"][0]
        print(
            f"  {d['title']}: p_raw={s['raw_prob']:.2%} -> p_cal={s['calibrated_prob']:.2%} "
            f"[{s['decision']} / {s['risk_band']}] | #1={top1['feature']} ({top1['contribution']:+.4f})"
        )
    print(f"Saved: {shap_json_out}, {shap_plot_out}, {demo_md_out} | RSS={_get_peak_rss_mb():.1f} MB")
    return {"global_shap": global_shap, "demos": demos}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute global SHAP importances (train only) and synthetic explanations.")
    parser.add_argument("--n-sample", type=int, default=GLOBAL_SAMPLE_SIZE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_explanations(n_sample=args.n_sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
