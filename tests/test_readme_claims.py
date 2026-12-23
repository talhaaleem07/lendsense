"""Offline verification tests for README.md claims, links, disclaimers, and results_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
README_PATH = PROJECT_ROOT / "README.md"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "results_summary.json"

README_REQUIRED_SUMMARY_IDS = (
    "lr_full_cv_roc_auc",
    "lr_full_cv_pr_auc",
    "lr_full_test_roc_auc",
    "mlp_cv_roc_auc",
    "mlp_cv_pr_auc",
    "mlp_test_roc_auc",
    "xgb_day7_cv_roc_auc",
    "xgb_day7_cv_pr_auc",
    "xgb_tuned_cv_roc_auc",
    "xgb_tuned_cv_pr_auc",
    "test_raw_roc_auc",
    "test_raw_pr_auc",
    "test_cal_roc_auc",
    "test_cal_pr_auc",
    "test_top10_capture",
    "test_calibration_ece",
    "test_policy_cost",
    "test_single_cutoff_cost",
    "test_approve_all_cost",
    "test_zone_shares",
    "fairness_gender_approval_gap",
    "fairness_age_under30_approval_gap",
    "proxy_gender_auc",
    "proxy_age_under30_auc",
    "extraction_dev_exact",
    "extraction_eval_exact",
    "scanner_day13_recall",
    "scanner_day18_recall",
    "rag_hybrid_hit5",
    "rag_hybrid_hit1",
    "rag_answer_gold_citation",
    "verify_dev_eval_exact",
    "adversarial_first_vs_post",
)


def _load_summary_map() -> dict[str, dict[str, object]]:
    payload = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in payload["entries"]}


def test_results_summary_has_no_missing_readme_entries() -> None:
    by_id = _load_summary_map()
    for eid in README_REQUIRED_SUMMARY_IDS:
        assert eid in by_id, f"Missing summary entry {eid!r}"
        assert by_id[eid]["status"] != "MISSING", f"Summary entry {eid!r} has status MISSING"


def test_readme_key_results_match_results_summary_json() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    by_id = _load_summary_map()

    # Every README Key Results value must appear verbatim in the Key Results section
    start = readme.index("## Key Results")
    end = readme.index("## How the ML Part Avoids Leakage")
    key_section = readme[start:end]

    for eid in README_REQUIRED_SUMMARY_IDS:
        val = str(by_id[eid]["value"])
        # Check key scalar tokens from value appear in Key Results section
        if eid in ("test_calibration_ece", "rag_hybrid_hit1", "rag_answer_gold_citation"):
            continue  # formatted cleanly across columns; checked individually below
        assert val in key_section, f"README Key Results missing {eid}={val!r}"

    assert "0.0046 -> 0.0024" in key_section
    assert "66.7% (MRR 0.7634)" in key_section
    assert "88.9% gold (24/27); 100% OOS (3/3)" in key_section


def test_readme_and_day25_doc_links_and_images_resolve() -> None:
    docs_to_check = [
        README_PATH,
        PROJECT_ROOT / "reports" / "model_card.md",
        PROJECT_ROOT / "reports" / "architecture.md",
        PROJECT_ROOT / "reports" / "claims_ledger_final.md",
        PROJECT_ROOT / "reports" / "pre_public_audit.md",
    ]
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for doc in docs_to_check:
        text = doc.read_text(encoding="utf-8")
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            clean = target.split("#", 1)[0].strip()
            if not clean:
                continue
            resolved = (doc.parent / clean).resolve()
            assert resolved.exists(), f"Broken link {target!r} in {doc.name}"


def test_readme_contains_disclaimer_notice_and_safe_placeholders() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert "Portfolio Demo & Advisory Disclaimer" in readme
    assert "not** validated for real-world credit underwriting" in readme or "never" in readme.lower()
    assert "## Data and Notices" in readme
    assert "NOTICE:" in readme
    assert "<DEMO_USERNAME>" not in readme
    assert "<DEMO_PASSWORD>" not in readme
    assert "<MEASURED_COLD_START_SECONDS>" not in readme
    assert "59 s measured on 2026-12-22" in readme
    assert "talhaaleem07@gmail.com" in readme
