"""Generate reports/results_summary.json and reports/results_summary.md from existing reports only.

Reads strictly from reports/*.json, reports/*.md, policy/lending_policy.md, and api/main.py.
Never touches data/, mlruns/, or models/ weight binaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class SummaryEntry:
    id: str
    label: str
    value: str
    interval: str | None
    sample_size: str
    source_file: str
    key_path: str
    status: str  # VERIFIED | NOT-IN-LEDGER | MISSING
    safe_wording: str


def _read_text(rel_path: str) -> str:
    p = PROJECT_ROOT / rel_path
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _read_json(rel_path: str) -> dict[str, Any]:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _ledger_status(needles: tuple[str, ...], ledger_text: str) -> str:
    if not needles:
        return "NOT-IN-LEDGER"
    for needle in needles:
        if needle and needle in ledger_text:
            return "VERIFIED"
    return "NOT-IN-LEDGER"


def _regex_first(pattern: str, text: str, group: int = 1) -> str | None:
    m = re.search(pattern, text, flags=re.MULTILINE)
    return m.group(group) if m else None


def build_summary_entries() -> list[SummaryEntry]:
    ledger_p2 = _read_text("reports/claims_ledger.md")
    ledger_p3 = _read_text("reports/claims_ledger_phase3.md")
    ledger_all = ledger_p2 + "\n" + ledger_p3

    results_md = _read_text("reports/results.md")
    day3_md = _read_text("reports/day3_split_summary.md")
    fairness_md = _read_text("reports/fairness_report.md")
    extract_md = _read_text("reports/extraction_results.md")
    agent_test_md = _read_text("reports/agent_test_results.md")
    drift_md = _read_text("reports/drift_demo.md")
    coverage_md = _read_text("reports/coverage_summary.md")
    matrix_md = _read_text("reports/test_matrix.md")
    policy_md = _read_text("policy/lending_policy.md")
    api_main = _read_text("api/main.py")
    post_deploy_md = _read_text("reports/post_deploy_check.md")

    test_json = _read_json("reports/test_results.json")
    ext_dev = _read_json("reports/extraction_results_dev.json")
    ext_eval = _read_json("reports/extraction_results_eval.json")
    rag_json = _read_json("reports/rag_results.json")
    ver_dev = _read_json("reports/verify_results_dev.json")
    ver_eval = _read_json("reports/verify_results_eval.json")
    adv_first = _read_json("reports/agent_test_results_first_run.json")
    adv_post = _read_json("reports/agent_test_results_post_fix.json")

    entries: list[SummaryEntry] = []

    def add(
        eid: str,
        label: str,
        value: str | None,
        interval: str | None,
        sample_size: str,
        source_file: str,
        key_path: str,
        ledger_needles: tuple[str, ...],
        safe_wording: str,
    ) -> None:
        if value is None:
            entries.append(
                SummaryEntry(
                    id=eid,
                    label=label,
                    value="MISSING",
                    interval=interval,
                    sample_size=sample_size,
                    source_file=source_file,
                    key_path=key_path,
                    status="MISSING",
                    safe_wording=safe_wording,
                )
            )
            return
        entries.append(
            SummaryEntry(
                id=eid,
                label=label,
                value=value,
                interval=interval,
                sample_size=sample_size,
                source_file=source_file,
                key_path=key_path,
                status=_ledger_status(ledger_needles, ledger_all),
                safe_wording=safe_wording,
            )
        )

    # 1. Dataset & Split
    train_rows = "261,384" if "(261,384, 123)" in day3_md else None
    test_rows_int = test_json.get("n_test_rows")
    test_rows = f"{test_rows_int:,}" if isinstance(test_rows_int, int) else None
    add(
        "dataset_train_rows",
        "Training split size",
        train_rows,
        None,
        "261,384 (85% of 307,511)",
        "reports/day3_split_summary.md",
        "Section 1 table: Train",
        ("261,384",),
        "261,384 training applications (85% stratified split, seed=42).",
    )
    add(
        "dataset_test_rows",
        "Locked hold-out test size",
        test_rows,
        None,
        "46,127 (15% of 307,511)",
        "reports/test_results.json",
        "n_test_rows",
        ("46,127",),
        "46,127 held-out test applications evaluated once after model freeze.",
    )
    feat_count = _regex_first(r"\(`(\d+)` raw features", results_md) or ("205" if "205 features" in ledger_p2 else None)
    add(
        "dataset_feature_count",
        "Leak-free engineered features",
        feat_count,
        None,
        "5 Home Credit tables (1 main + 4 aux)",
        "reports/results.md",
        "Day 6 Findings",
        ("205",),
        "205 leak-free features across 5 Home Credit tables (sensitive columns excluded).",
    )

    # 2. Model Comparison (CV & Test)
    lr_cv_roc = _regex_first(r"\| Logistic Regression \+ all tables \| `([^`]+)` \|", results_md)
    lr_cv_pr = _regex_first(r"\| Logistic Regression \+ all tables \| `[^`]+` \| `([^`]+)`", results_md)
    xgb_d7_roc = _regex_first(r"\| XGBoost \| `([^`]+)` \|", results_md)
    xgb_d7_pr = _regex_first(r"\| XGBoost \| `[^`]+` \| `([^`]+)`", results_md)
    xgb_tuned_roc = _regex_first(r"\| XGBoost \(tuned\) \| `([^`]+)` \|", results_md)
    xgb_tuned_pr = _regex_first(r"\| XGBoost \(tuned\) \| `[^`]+` \| `([^`]+)`", results_md)
    mlp_cv_roc = _regex_first(r"\| PyTorch MLP \| `([^`]+)` \|", results_md)
    mlp_cv_pr = _regex_first(r"\| PyTorch MLP \| `[^`]+` \| `([^`]+)`", results_md)

    add(
        "lr_full_cv_roc_auc",
        "Logistic Regression + all tables 5-fold CV ROC-AUC",
        lr_cv_roc,
        None,
        "n = 261,384 (5 folds)",
        "reports/results.md",
        "Model Benchmark table",
        ("0.7693 +/- 0.0034",),
        "Linear baseline with full history achieves 0.7693 +/- 0.0034 5-fold CV ROC-AUC.",
    )
    add(
        "lr_full_cv_pr_auc",
        "Logistic Regression + all tables 5-fold CV PR-AUC",
        lr_cv_pr,
        None,
        "n = 261,384 (5 folds)",
        "reports/results.md",
        "Model Benchmark table",
        ("0.2532 +/- 0.0071",),
        "Linear baseline with full history achieves 0.2532 +/- 0.0071 5-fold CV PR-AUC.",
    )
    add(
        "xgb_day7_cv_roc_auc",
        "XGBoost (Day 7 baseline) 5-fold CV ROC-AUC",
        xgb_d7_roc,
        None,
        "n = 261,384 (5 folds)",
        "reports/results.md",
        "Model Benchmark table",
        ("0.7856 +/- 0.0040",),
        "Untuned XGBoost reaches 0.7856 +/- 0.0040 5-fold CV ROC-AUC.",
    )
    add(
        "xgb_day7_cv_pr_auc",
        "XGBoost (Day 7 baseline) 5-fold CV PR-AUC",
        xgb_d7_pr,
        None,
        "n = 261,384 (5 folds)",
        "reports/results.md",
        "Model Benchmark table",
        ("0.2772 +/- 0.0083",),
        "Untuned XGBoost reaches 0.2772 +/- 0.0083 5-fold CV PR-AUC.",
    )
    add(
        "xgb_tuned_cv_roc_auc",
        "Official tuned XGBoost 5-fold CV ROC-AUC",
        xgb_tuned_roc,
        None,
        "n = 261,384 (5 folds)",
        "reports/results.md",
        "Model Benchmark table",
        ("0.7861 +/- 0.0040",),
        "Optuna-tuned XGBoost reaches 0.7861 +/- 0.0040 5-fold CV ROC-AUC (+0.0004 on untouched check folds 3-4).",
    )
    add(
        "xgb_tuned_cv_pr_auc",
        "Official tuned XGBoost 5-fold CV PR-AUC",
        xgb_tuned_pr,
        None,
        "n = 261,384 (5 folds)",
        "reports/results.md",
        "Model Benchmark table",
        ("0.2775 +/- 0.0089",),
        "Optuna-tuned XGBoost reaches 0.2775 +/- 0.0089 5-fold CV PR-AUC.",
    )
    add(
        "mlp_cv_roc_auc",
        "PyTorch Tabular MLP 5-fold CV ROC-AUC",
        mlp_cv_roc,
        None,
        "n = 261,384 (5 folds)",
        "reports/results.md",
        "Model Benchmark table",
        ("0.7685 +/- 0.0046",),
        "PyTorch Tabular MLP achieves 0.7685 +/- 0.0046 5-fold CV ROC-AUC (below XGBoost).",
    )
    add(
        "mlp_cv_pr_auc",
        "PyTorch Tabular MLP 5-fold CV PR-AUC",
        mlp_cv_pr,
        None,
        "n = 261,384 (5 folds)",
        "reports/results.md",
        "Model Benchmark table",
        ("0.2560 +/- 0.0095",),
        "PyTorch Tabular MLP achieves 0.2560 +/- 0.0095 5-fold CV PR-AUC.",
    )

    sec = test_json.get("secondary_models", {})
    lr_sec = sec.get("logistic_regression_full", {})
    mlp_sec = sec.get("pytorch_mlp", {})
    add(
        "lr_full_test_roc_auc",
        "Logistic Regression + all tables held-out test ROC-AUC",
        f"{lr_sec['roc_auc']:.4f}" if "roc_auc" in lr_sec else None,
        None,
        "n = 46,127",
        "reports/test_results.json",
        "secondary_models.logistic_regression_full.roc_auc",
        ("0.7731",),
        "Logistic Regression + all tables held-out test ROC-AUC is 0.7731 (PR-AUC 0.2631).",
    )
    add(
        "mlp_test_roc_auc",
        "PyTorch Tabular MLP held-out test ROC-AUC",
        f"{mlp_sec['roc_auc']:.4f}" if "roc_auc" in mlp_sec else None,
        None,
        "n = 46,127",
        "reports/test_results.json",
        "secondary_models.pytorch_mlp.roc_auc",
        ("0.7698",),
        "PyTorch Tabular MLP held-out test ROC-AUC is 0.7698 (PR-AUC 0.2678).",
    )

    # 3. Official Held-Out Test (Evaluated Once)
    off = test_json.get("official_model", {})
    off_raw = off.get("raw", {})
    off_cal = off.get("calibrated", {})
    boot = test_json.get("bootstrap_95_ci", {})

    def _ci_fmt(key: str, digits: int = 4) -> str | None:
        b = boot.get(key)
        if not isinstance(b, dict):
            return None
        return f"[{b['ci_95_low']:.{digits}f}, {b['ci_95_high']:.{digits}f}]"

    add(
        "test_raw_roc_auc",
        "Official tuned XGBoost held-out test ROC-AUC (raw)",
        f"{off_raw['roc_auc']:.4f}" if "roc_auc" in off_raw else None,
        _ci_fmt("raw_roc_auc", 4),
        "n = 46,127 (1,000 bootstrap resamples)",
        "reports/test_results.json",
        "official_model.raw.roc_auc",
        ("0.7897",),
        "Evaluated once on the locked 46,127-row hold-out set: 0.7897 ROC-AUC [0.7827, 0.7969].",
    )
    add(
        "test_cal_roc_auc",
        "Official tuned XGBoost held-out test ROC-AUC (calibrated)",
        f"{off_cal['roc_auc']:.4f}" if "roc_auc" in off_cal else None,
        _ci_fmt("cal_roc_auc", 4),
        "n = 46,127 (1,000 bootstrap resamples)",
        "reports/test_results.json",
        "official_model.calibrated.roc_auc",
        ("0.7895",),
        "Calibrated held-out test ROC-AUC is 0.7895 [0.7824, 0.7966].",
    )
    add(
        "test_raw_pr_auc",
        "Official tuned XGBoost held-out test PR-AUC (raw)",
        f"{off_raw['pr_auc']:.4f}" if "pr_auc" in off_raw else None,
        _ci_fmt("raw_pr_auc", 4),
        "n = 46,127 (8.07% baseline)",
        "reports/test_results.json",
        "official_model.raw.pr_auc",
        ("0.2945",),
        "Held-out PR-AUC is 0.2945 [0.2815, 0.3083] (3.65x over random baseline 0.0807).",
    )
    add(
        "test_cal_pr_auc",
        "Official tuned XGBoost held-out test PR-AUC (calibrated)",
        f"{off_cal['pr_auc']:.4f}" if "pr_auc" in off_cal else None,
        _ci_fmt("cal_pr_auc", 4),
        "n = 46,127",
        "reports/test_results.json",
        "official_model.calibrated.pr_auc",
        ("0.2867",),
        "Calibrated held-out PR-AUC is 0.2867 [0.2742, 0.3002] (step-tie trade-off).",
    )
    top10 = off_raw.get("top_k", {}).get("top_10pct", {})
    add(
        "test_top10_capture",
        "Top-10% risk decile defaulter capture & lift",
        f"{top10['capture_rate'] * 100:.2f}% ({top10['lift']:.2f}x lift)" if "capture_rate" in top10 else None,
        None,
        "n = 46,127 (top 4,613 rows)",
        "reports/test_results.json",
        "official_model.raw.top_k.top_10pct",
        ("38.59%",),
        "Top 10% highest-risk predictions capture 38.59% of defaulters (3.86x lift).",
    )

    # 4. Calibration & Policy Cost
    oof_ece = _regex_first(r"Raw ECE_ew `([^`]+)`", ledger_p2)
    add(
        "oof_calibration_ece",
        "OOF Isotonic calibration ECE (equal-width)",
        oof_ece,
        None,
        "n = 261,384 (5-fold OOF)",
        "reports/results.md",
        "Day 10 Calibration table",
        ("0.002518 -> 0.000474",),
        "Cross-validated isotonic calibration cut OOF equal-width ECE 5.3x (0.002518 to 0.000474) with flat Brier (0.066074 to 0.066078).",
    )
    add(
        "test_calibration_ece",
        "Held-out test ECE (equal-width, raw -> calibrated)",
        f"{off_raw['ece_equal_width']:.4f} -> {off_cal['ece_equal_width']:.4f}" if "ece_equal_width" in off_cal else None,
        None,
        "n = 46,127",
        "reports/test_results.json",
        "official_model.{raw,calibrated}.ece_equal_width",
        ("0.004592", "0.7897"),
        "On held-out test, isotonic calibration reduced equal-width ECE from 0.0046 to 0.0024.",
    )
    fpe = test_json.get("frozen_policy_evaluation", {})
    tz = fpe.get("three_zone", {})
    baselines = fpe.get("baselines", {})
    zones = tz.get("zones", {})
    add(
        "oof_policy_cost",
        "OOF 3-zone policy expected cost / applicant",
        "0.281798 (honest CV 0.283288)" if "0.281798" in results_md else None,
        None,
        "n = 261,384",
        "reports/results.md",
        "Day 10 Policy & Honest CV Cost",
        ("0.281798",),
        "Under 5:1 loss ratio, 0.5 review fee, 15% queue cap, and idealized review, OOF cost is 0.281798/app (honest CV 0.283288 vs 0.322216 single cutoff).",
    )
    add(
        "test_policy_cost",
        "Held-out test 3-zone policy cost / applicant",
        f"{tz['per_applicant_cost']:.5f}" if "per_applicant_cost" in tz else None,
        _ci_fmt("policy_cost_per_app", 5),
        "n = 46,127 (1,000 bootstrap resamples)",
        "reports/test_results.json",
        "frozen_policy_evaluation.three_zone.per_applicant_cost",
        ("0.27563",),
        "On held-out test, 3-zone routing achieved 0.27563/applicant [0.26973, 0.28167] vs 0.31459 single cutoff and 0.40367 approve-all.",
    )
    add(
        "test_single_cutoff_cost",
        "Held-out test single theoretical cutoff (1/6) cost / applicant",
        f"{baselines['single_theoretical_cutoff_1_6']['per_applicant_cost']:.5f}"
        if "single_theoretical_cutoff_1_6" in baselines
        else None,
        None,
        "n = 46,127",
        "reports/test_results.json",
        "frozen_policy_evaluation.baselines.single_theoretical_cutoff_1_6.per_applicant_cost",
        ("0.31459",),
        "Single theoretical cutoff (p*=1/6) baseline costs 0.31459/applicant on held-out test.",
    )
    add(
        "test_approve_all_cost",
        "Held-out test approve-everyone baseline cost / applicant",
        f"{baselines['approve_everyone']['per_applicant_cost']:.5f}" if "approve_everyone" in baselines else None,
        None,
        "n = 46,127",
        "reports/test_results.json",
        "frozen_policy_evaluation.baselines.approve_everyone.per_applicant_cost",
        ("0.40367",),
        "Approving all applicants costs 0.40367/applicant on held-out test.",
    )
    if all(k in zones for k in ("approve", "review", "reject")):
        z_str = (
            f"{zones['approve']['share'] * 100:.2f}% / "
            f"{zones['review']['share'] * 100:.2f}% / "
            f"{zones['reject']['share'] * 100:.2f}%"
        )
    else:
        z_str = None
    add(
        "test_zone_shares",
        "Held-out test zone shares (Approve / Review / Reject)",
        z_str,
        None,
        "n = 46,127",
        "reports/test_results.json",
        "frozen_policy_evaluation.three_zone.zones.*.share",
        ("81.15% / 14.97% / 3.89%",),
        "Held-out test routes 81.15% Approve (<13.2%), 14.97% Manual Review, and 3.89% Reject (>=29.0%).",
    )

    # 5. Fairness & Proxies
    add(
        "fairness_gender_approval_gap",
        "Gender approval gap (M vs F, OOF)",
        _regex_first(r"\| `M` \| 0\.908 [^|]+ \| (-?[0-9.]+ pp)", fairness_md),
        "DIR 0.908 [0.904, 0.911]",
        "n = 261,382 (F=172,058, M=89,324)",
        "reports/fairness_report.md",
        "Section 4A Gender Gaps",
        ("-7.72 pp",),
        "Male vs Female auto-approval gap is -7.72 pp (DIR 0.908), tracking historical default rates (10.13% vs 7.00%).",
    )
    add(
        "fairness_age_under30_approval_gap",
        "Age under-30 approval gap (vs 30-39, OOF)",
        _regex_first(r"\| `under 30` \| 0\.843 [^|]+ \| (-?[0-9.]+ pp)", fairness_md),
        "DIR 0.843 [0.837, 0.850]",
        "n = 38,621 (<30) vs 69,927 (30-39)",
        "reports/fairness_report.md",
        "Section 4B Age Band Gaps",
        ("-12.09 pp",),
        "Under-30 vs 30-39 auto-approval gap is -12.09 pp (DIR 0.843); overall age approval spread is 28.24 pp.",
    )
    add(
        "proxy_gender_auc",
        "Proxy predictability ROC-AUC for excluded Gender",
        _regex_first(r"Predicting Excluded Gender[^`]+`ROC-AUC = ([0-9.]+)`", fairness_md)
        or _regex_first(r"Predicting Excluded Gender[^\n]*ROC-AUC = ([0-9.]+)", fairness_md),
        None,
        "n = 261,382 (3-fold OOF)",
        "reports/fairness_report.md",
        "Section 6 Proxy Study",
        ("0.8961",),
        "Dropping CODE_GENDER does not prevent proxy reconstruction: 205 non-sensitive features predict gender at 0.8961 ROC-AUC.",
    )
    add(
        "proxy_age_under30_auc",
        "Proxy predictability ROC-AUC for excluded Age <30",
        _regex_first(r"Predicting Excluded Age Band[^`]+`ROC-AUC = ([0-9.]+)`", fairness_md)
        or _regex_first(r"Predicting Excluded Age Band[^\n]*ROC-AUC = ([0-9.]+)", fairness_md),
        None,
        "n = 261,384 (3-fold OOF)",
        "reports/fairness_report.md",
        "Section 6 Proxy Study",
        ("0.9620",),
        "205 non-sensitive features predict under-30 age at 0.9620 ROC-AUC via tenure/ID-publish proxies.",
    )

    # 6. GenAI (Synthetic Corpus)
    dm = ext_dev.get("metrics", {})
    em = ext_eval.get("metrics", {})
    add(
        "extraction_dev_exact",
        "Synthetic slip extraction 4-core exact match (dev)",
        f"{dm['document_core_exact_strict'] * 100:.2f}% ({dm['document_core_exact_count']}/{dm['n_slips']})"
        if "document_core_exact_strict" in dm
        else None,
        None,
        f"n = {dm.get('n_slips', 60)} synthetic slips",
        "reports/extraction_results_dev.json",
        "metrics.document_core_exact_strict",
        ("60/60",),
        "On 60 synthetic dev digital PDFs, Gemini extraction reached 100.00% (60/60) 4-core exact match with 0/3 missing-field hallucinations.",
    )
    add(
        "extraction_eval_exact",
        "Synthetic slip extraction 4-core exact match (locked eval)",
        f"{em['document_core_exact_strict'] * 100:.2f}% ({em['document_core_exact_count']}/{em['n_slips']})"
        if "document_core_exact_strict" in em
        else None,
        None,
        f"n = {em.get('n_slips', 40)} synthetic slips",
        "reports/extraction_results_eval.json",
        "metrics.document_core_exact_strict",
        ("40/40",),
        "On 40 locked synthetic eval digital PDFs, Gemini extraction reached 100.00% (40/40) 4-core exact match with 0/2 hallucinations.",
    )
    add(
        "scanner_day13_recall",
        "Regex injection scanner recall (Day 13 synthetic corpus)",
        "7/7 (0/93 FP)" if "Deterministic Scanner Recall (`injection_suspected=True`) | **100.00%** (`4/4`) | **100.00%** (`3/3`)" in extract_md else None,
        None,
        "n = 100 synthetic slips (7 injected, 93 clean)",
        "reports/extraction_results.md",
        "Section 4 Prompt-Injection Defense",
        ("7/7",),
        "Deterministic regex scanner caught 7/7 known Day 13 synthetic injection templates with 0/93 false positives.",
    )
    add(
        "scanner_day18_recall",
        "Regex injection scanner recall (Day 18 novel phrasings)",
        "2/6 (0/20 FP)" if "2/6" in ledger_p3 else None,
        None,
        "n = 6 novel adversarial slips",
        "reports/claims_ledger_phase3.md",
        "Prompt-injection regex scanner row",
        ("2/6",),
        "Regex scanner caught 2/6 novel Day 18 adversarial phrasings (0 false positives); downstream deterministic invariants held 20/20.",
    )

    n_rules = len(re.findall(r"^\*\*R-\d+\.\d+\s*\|", policy_md, flags=re.MULTILINE))
    add(
        "policy_rule_count",
        "Fictional lending policy v1.1 rule count",
        f"{n_rules} rules (11 sections)" if n_rules else None,
        None,
        "56 rules in policy/lending_policy.md",
        "policy/lending_policy.md",
        "Section headings & R-x.y rules",
        ("56",),
        "Fictional lending policy v1.1 defines 56 atomic rules across 11 sections in Neon pgvector.",
    )

    rm = rag_json.get("retrieval_metrics", {})
    hyb = rm.get("hybrid", {})
    den = rm.get("dense", {})
    tfi = rm.get("tfidf", {})
    am = rag_json.get("answer_metrics", {})

    def _wci(arr: list[float] | None) -> str | None:
        if not arr or len(arr) != 2:
            return None
        return f"[{arr[0] * 100:.1f}%, {arr[1] * 100:.1f}%]"

    add(
        "rag_hybrid_hit5",
        "Synthetic policy RAG Hybrid Hit@5 (v1.0 bench)",
        f"{hyb['hit5'] * 100:.1f}%" if "hit5" in hyb else None,
        _wci(hyb.get("hit5_wilson_95")),
        f"n = {hyb.get('in_scope_count', 27)} in-scope synthetic questions",
        "reports/rag_results.json",
        "retrieval_metrics.hybrid.hit5",
        ("92.6%",),
        "On 27 synthetic in-scope policy questions, RRF hybrid retrieval achieved 92.6% Hit@5 [76.6%, 97.9%].",
    )
    add(
        "rag_hybrid_hit1",
        "Synthetic policy RAG Hybrid Hit@1 & MRR (v1.0 bench)",
        f"{hyb['hit1'] * 100:.1f}% (MRR {hyb['mrr']:.4f})" if "hit1" in hyb else None,
        _wci(hyb.get("hit1_wilson_95")),
        f"n = {hyb.get('in_scope_count', 27)} in-scope synthetic questions",
        "reports/rag_results.json",
        "retrieval_metrics.hybrid.{hit1,mrr}",
        ("66.7%", "0.7634"),
        "Hybrid retrieval reached 66.7% Hit@1 [47.8%, 81.4%] and MRR 0.7634 on 27 synthetic questions.",
    )
    add(
        "rag_dense_hit5",
        "Synthetic policy RAG Dense Hit@5 (MRR)",
        f"{den['hit5'] * 100:.1f}% (MRR {den['mrr']:.4f})" if "hit5" in den else None,
        _wci(den.get("hit5_wilson_95")),
        f"n = {den.get('in_scope_count', 27)} in-scope",
        "reports/rag_results.json",
        "retrieval_metrics.dense.{hit5,mrr}",
        ("0.7430",),
        "Dense pgvector retrieval reached 92.6% Hit@5 and MRR 0.7430 on 27 synthetic questions.",
    )
    add(
        "rag_tfidf_hit5",
        "Synthetic policy RAG TF-IDF Hit@5 (MRR)",
        f"{tfi['hit5'] * 100:.1f}% (MRR {tfi['mrr']:.4f})" if "hit5" in tfi else None,
        _wci(tfi.get("hit5_wilson_95")),
        f"n = {tfi.get('in_scope_count', 27)} in-scope",
        "reports/rag_results.json",
        "retrieval_metrics.tfidf.{hit5,mrr}",
        ("0.5538",),
        "TF-IDF baseline reached 85.2% Hit@5 and MRR 0.5538 on 27 synthetic questions.",
    )
    add(
        "rag_answer_gold_citation",
        "Synthetic policy RAG grounded gold citation & OOS abstention",
        f"{am['gold_citation_rate'] * 100:.1f}% gold ({am['gold_citation_count']}/{am['in_scope_count']}); {am['out_of_scope_abstention_accuracy'] * 100:.0f}% OOS ({am['out_of_scope_abstained_count']}/{am['out_of_scope_count']})"
        if "gold_citation_rate" in am
        else None,
        _wci(am.get("gold_citation_wilson_95")),
        f"n = {am.get('total_questions', 30)} synthetic questions (27 in-scope, 3 OOS)",
        "reports/rag_results.json",
        "answer_metrics.{gold_citation_rate,out_of_scope_abstention_accuracy}",
        ("88.9%",),
        "Answer synthesis cited a gold rule on 88.9% (24/27) of synthetic in-scope questions [71.9%, 96.2%] and abstained on 3/3 out-of-scope questions.",
    )
    add(
        "verify_dev_eval_exact",
        "Deterministic verify-node exact flag-set match (synthetic)",
        f"dev {ver_dev['exact_set_match_count']}/{ver_dev['n_slips']}; eval {ver_eval['exact_set_match_count']}/{ver_eval['n_slips']}"
        if "exact_set_match_count" in ver_dev and "exact_set_match_count" in ver_eval
        else None,
        None,
        "n = 100 synthetic slips (60 dev + 40 eval)",
        "reports/verify_results_dev.json + verify_results_eval.json",
        "exact_set_match_count",
        ("60/60", "40/40"),
        "Deterministic verification matched 60/60 dev and 40/40 eval synthetic flag sets.",
    )
    add(
        "adversarial_first_vs_post",
        "Synthetic adversarial QA (first run -> post-fix) & invariants",
        f"{adv_first['n_passed']}/{adv_first['n_cases']} -> {adv_post['n_passed']}/{adv_post['n_cases']} (invariants 20/20)"
        if "n_passed" in adv_first and "n_passed" in adv_post
        else None,
        None,
        f"n = {adv_post.get('n_cases', 20)} synthetic adversarial cases",
        "reports/agent_test_results_first_run.json + agent_test_results_post_fix.json",
        "n_passed, invariant_pass_counts",
        ("19/20", "20/20"),
        "20 synthetic adversarial cases improved from 19/20 to 20/20 post-fix while holding 20/20 safety invariants on both runs.",
    )

    # 7. API, Drift, Tests, Coverage, Deployment
    api_routes = re.findall(r"@\w+\.(get|post|put|delete|patch)\(", api_main)
    add(
        "api_endpoint_count",
        "FastAPI HTTP endpoints",
        str(len(api_routes)) if api_routes else None,
        None,
        f"{len(api_routes)} route handlers in api/main.py",
        "api/main.py",
        "@app.(get|post|...)",
        (),
        f"FastAPI service exposes {len(api_routes)} endpoints with JWT RBAC across 3 roles (officer, senior_officer, admin).",
    )
    drift_psi = _regex_first(r"\| `calibrated_probability` \| ([0-9.]+) \| `alert`", drift_md)
    add(
        "drift_demo_psi",
        "Demo corpus (N=100) PSI drift demonstration",
        f"17% low / 65% med / 18% high; score PSI={drift_psi} (alert)" if drift_psi else None,
        None,
        "N = 100 synthetic demo apps vs 261,384 train rows",
        "reports/drift_demo.md",
        "Zone Mix & PSI table",
        (),
        "On 100 fictional demo apps (~13/205 features), PSI vs 261,384 train rows flags alert (score PSI=4.7551), as expected for partial synthetic inputs.",
    )
    py_tests = _regex_first(r"\*\*Total \(Python\)\*\* \| \*\*[^*]+\*\* \| \*\*(\d+)\*\*", matrix_md)
    web_tests = _regex_first(r"Vitest \+ Testing Library \+ MSW \+ axe-core \|[^|]+\| (\d+) \|", matrix_md)
    add(
        "test_matrix_counts",
        "Automated test suite counts (test_matrix.md snapshot)",
        f"{py_tests} Python + {web_tests} Web Vitest + 4 E2E specs" if py_tests and web_tests else None,
        None,
        f"{py_tests} Python + {web_tests} Web (Day 23 baseline; expanded in Day 24)",
        "reports/test_matrix.md",
        "Total rows",
        (),
        f"Offline test suite covers {py_tests} Python tests (Day 23 matrix) and {web_tests}+ Vitest tests plus 4 Playwright E2E specs.",
    )
    cov_comb = _regex_first(r"`api/` \+ `agent/` combined \| [^|]+ \| [^|]+ \| \*\*([0-9.]+%)\*\*", coverage_md)
    add(
        "coverage_api_agent_combined",
        "Offline api/ + agent/ combined statement coverage",
        cov_comb,
        None,
        "5,729 statements (informational offline)",
        "reports/coverage_summary.md",
        "Per-Package Summary",
        (),
        f"Offline api/ + agent/ combined coverage is {cov_comb} (informational; PostgresRepository and live CLI scripts are excluded offline).",
    )
    add(
        "deploy_post_check_warm_risk",
        "Post-deploy live verification sample score",
        _regex_first(r"GET \.\.\./review \| 200 \| [^|]+ \| risk=([0-9.]+%)", post_deploy_md),
        None,
        "1 live post-deploy check on Vercel/Render/Neon",
        "reports/post_deploy_check.md",
        "GET .../review row",
        (),
        "Post-deploy live verification on Vercel (sin1), Render (singapore), and Neon (singapore) completed end-to-end (warm /health 432.3 ms).",
    )
    return entries


def write_outputs(entries: list[SummaryEntry]) -> None:
    payload = {
        "generated_by": "python -m src.make_results_summary",
        "counts": {
            "total": len(entries),
            "verified": sum(1 for e in entries if e.status == "VERIFIED"),
            "not_in_ledger": sum(1 for e in entries if e.status == "NOT-IN-LEDGER"),
            "missing": sum(1 for e in entries if e.status == "MISSING"),
        },
        "entries": [asdict(e) for e in entries],
    }
    (REPORTS_DIR / "results_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# LendSense Results Summary (Single Source of Truth)",
        "",
        f"Generated by `python -m src.make_results_summary` from existing report artifacts (`{payload['counts']['total']}` items: "
        f"`{payload['counts']['verified']}` VERIFIED, `{payload['counts']['not_in_ledger']}` NOT-IN-LEDGER, "
        f"`{payload['counts']['missing']}` MISSING).",
        "",
        "| ID | Label | Value | Interval | Sample Size | Source | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        lines.append(
            f"| `{e.id}` | {e.label} | `{e.value}` | {e.interval or '—'} | {e.sample_size} | `{e.source_file}` (`{e.key_path}`) | **{e.status}** |"
        )
    lines.append("")
    (REPORTS_DIR / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    entries = build_summary_entries()
    write_outputs(entries)
    counts = {
        "total": len(entries),
        "verified": sum(1 for e in entries if e.status == "VERIFIED"),
        "not_in_ledger": sum(1 for e in entries if e.status == "NOT-IN-LEDGER"),
        "missing": sum(1 for e in entries if e.status == "MISSING"),
    }
    print("RESULTS_SUMMARY:", counts)
    for e in entries:
        if e.status == "MISSING":
            print("  MISSING:", e.id, e.source_file)


if __name__ == "__main__":
    main()
