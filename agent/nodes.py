"""LangGraph nodes and deterministic business logic for LendSense underwriting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import difflib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable

import joblib
from langgraph.types import interrupt
import numpy as np
import pandas as pd
import xgboost as xgb

from agent.memo import draft_memo
from agent.params import (
    DEFAULT_APPLICATION_DATE,
    DEFAULT_POLICY_MD_PATH,
    DEFAULT_POLICY_THRESHOLDS_PATH,
    PolicyParams,
    compute_months_old,
    load_policy_params,
)
from agent.inference import (
    ADDITIVITY_ATOL,
    DEFAULT_CATEGORIES_OUT_PATH,
    DEFAULT_FINAL_META_PATH,
    DEFAULT_XGB_FINAL_PATH,
    apply_categories,
    apply_policy,
    explain_applicant,
    load_categories,
    load_policy_thresholds,
    risk_band,
    verify_no_dropped_cols,
)
from src.extract import (
    ExtractionResult,
    SalarySlipExtraction,
    extract_pdf_text,
    extract_slip,
    validate_slip_path,
)
from src.features import add_ratios
from src.llm import DEFAULT_CACHE_DIR, GeminiAuthError, GeminiClient, LLMClient
from src.policy_docs import parse_rules
from src.policy_store import EmbeddingClient, GeminiEmbeddingClient, PolicyVectorStore, PostgresPolicyStore
from src.rag import TfidfPolicyIndex, answer_policy_question, retrieve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIBRATOR_PATH = PROJECT_ROOT / "models" / "calibrator_isotonic.joblib"
DEFAULT_AUDIT_DIR = PROJECT_ROOT / "models" / "agent_runs"

VALID_HUMAN_ACTIONS: tuple[str, ...] = ("approve", "decline", "request_documents", "escalate")
MAX_HUMAN_PROMPTS = 5

RECOMMENDATION_TO_HUMAN_ACTION: dict[str, str] = {
    "approve_eligible": "approve",
    "recommend_decline": "decline",
    "request_documents": "request_documents",
    "escalate_senior_review": "escalate",
}


_IDENTITY_LINE_PATTERNS: dict[str, re.Pattern[str]] = {
    "employee_name": re.compile(
        r"^(?:Employee(?:\s+Name)?|Applicant(?:\s+Name)?|Full\s+Name)\s*:\s*(.+)$",
        re.IGNORECASE,
    ),
    "employer_name": re.compile(
        r"^(?:Employer(?:\s+Name)?|Organization|Company(?:\s+Name)?)\s*:\s*(.+)$",
        re.IGNORECASE,
    ),
}


def _norm_identity(text: Any) -> str:
    if text is None:
        return ""
    cleaned = re.sub(r"[^\w\s]", " ", str(text).casefold())
    return " ".join(cleaned.split())


def _extract_labeled_identity_lines(raw_text: str | None, field_key: str) -> list[str]:
    if not raw_text:
        return []
    pat = _IDENTITY_LINE_PATTERNS.get(field_key)
    if pat is None:
        return []
    values: list[str] = []
    for raw_line in raw_text.splitlines():
        m = pat.match(raw_line.strip())
        if m:
            # Drop trailing sibling columns separated by '|' if present on the same line
            val = m.group(1).split("|")[0].strip()
            if val:
                values.append(val)
    return values


def _check_identity_field(
    *,
    field_key: str,
    slip_val: str | None,
    form_val: str | None,
    raw_slip_text: str | None,
    threshold: float,
    flag_name: str,
    policy_rules: list[dict[str, Any]],
    label: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compare LLM-extracted identity AND raw colon-labeled PDF lines against form value."""
    if not (slip_val and form_val):
        return {"passed": None, "similarity": None}, None

    norm_s = _norm_identity(slip_val)
    norm_f = _norm_identity(form_val)
    llm_sim = 1.0 if norm_s == norm_f else difflib.SequenceMatcher(None, norm_s, norm_f).ratio()

    raw_candidates = _extract_labeled_identity_lines(raw_slip_text, field_key)
    raw_sim: float | None = None
    if raw_candidates:
        raw_sims = [
            1.0
            if _norm_identity(cand) == norm_f
            else difflib.SequenceMatcher(None, _norm_identity(cand), norm_f).ratio()
            for cand in raw_candidates
        ]
        raw_sim = min(raw_sims)

    eff_sim = llm_sim if raw_sim is None else min(llm_sim, raw_sim)
    check_info: dict[str, Any] = {
        "passed": eff_sim >= threshold,
        "similarity": round(eff_sim, 4),
    }
    if raw_sim is not None:
        check_info["llm_similarity"] = round(llm_sim, 4)
        check_info["raw_line_similarity"] = round(raw_sim, 4)

    if eff_sim < threshold:
        mismatch_source = (
            "raw slip labeled field"
            if (raw_sim is not None and raw_sim < threshold <= llm_sim)
            else "extracted slip field"
        )
        flag_entry = {
            "flag": flag_name,
            "severity": "mismatch",
            "similarity": round(eff_sim, 4),
            "rule_ids": find_rules_by_tags(policy_rules, {flag_name}),
            "summary": f"Slip {label} ({mismatch_source}) does not match application {label} (similarity={eff_sim:.2f}).",
        }
        return check_info, flag_entry

    return check_info, None


def find_rules_by_tags(
    rules: list[dict[str, Any]],
    required_tags: set[str],
    *,
    exclude_tags: set[str] = frozenset(),
) -> list[str]:
    """Resolve governing rule IDs dynamically from parsed policy tags (no hard-coding)."""
    matched: list[str] = []
    for r in rules:
        r_tags = set(r.get("tags") or [])
        if required_tags.issubset(r_tags) and not (exclude_tags & r_tags):
            matched.append(r["rule_id"])
    return matched


@dataclass
class AgentRuntime:
    """Runtime dependencies and cached model/policy artifacts for graph execution."""

    params: PolicyParams = field(default_factory=load_policy_params)
    policy_rules: list[dict[str, Any]] = field(
        default_factory=lambda: parse_rules(DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8"))
    )
    llm_client: LLMClient | None = None
    embedder: EmbeddingClient | None = None
    policy_store: PolicyVectorStore | None = None
    tfidf_index: TfidfPolicyIndex | None = None
    enable_rag_answer: bool = True
    audit_dir: Path = DEFAULT_AUDIT_DIR
    thresholds_path: Path = DEFAULT_POLICY_THRESHOLDS_PATH
    meta_path: Path = DEFAULT_FINAL_META_PATH
    categories_path: Path = DEFAULT_CATEGORIES_OUT_PATH
    xgb_model_path: Path = DEFAULT_XGB_FINAL_PATH
    calibrator_path: Path = DEFAULT_CALIBRATOR_PATH

    # Optional fake/mocked scorer for offline tests: (row_df) -> dict with raw_probability, calibrated_probability, zone, model_version, calibrator_version, top_factors
    fake_scorer: Callable[[pd.DataFrame], dict[str, Any]] | None = None
    # Optional pre-cached extraction map (used strictly in offline verify evaluation)
    preloaded_extractions: dict[str, dict[str, Any]] | None = None
    redact_pii_before_llm: bool = True
    min_input_coverage: float = 0.0
    disable_llm_disk_cache: bool = False

    _booster: xgb.Booster | None = field(default=None, init=False, repr=False)
    _calibrator: Any = field(default=None, init=False, repr=False)
    _meta: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _categories: dict[str, list[str]] | None = field(default=None, init=False, repr=False)
    _thresholds: dict[str, Any] | None = field(default=None, init=False, repr=False)

    def get_tfidf_index(self) -> TfidfPolicyIndex:
        if self.tfidf_index is None:
            self.tfidf_index = TfidfPolicyIndex(self.policy_rules)
        return self.tfidf_index

    def get_llm_client(self) -> LLMClient:
        if self.llm_client is None:
            cache_dir = None if self.disable_llm_disk_cache else DEFAULT_CACHE_DIR
            self.llm_client = GeminiClient(cache_dir=cache_dir)
        return self.llm_client

    def get_embedder(self) -> EmbeddingClient:
        if self.embedder is None:
            self.embedder = GeminiEmbeddingClient(cache_dir=DEFAULT_CACHE_DIR)
        return self.embedder

    def get_policy_store(self) -> PolicyVectorStore:
        if self.policy_store is None:
            self.policy_store = PostgresPolicyStore()
        return self.policy_store

    def get_meta_and_categories(self) -> tuple[dict[str, Any], dict[str, list[str]]]:
        if self._meta is None:
            self._meta = json.loads(Path(self.meta_path).read_text(encoding="utf-8"))
        if self._categories is None:
            self._categories = load_categories(self.categories_path)
        return self._meta, self._categories

    def get_thresholds(self) -> dict[str, Any]:
        if self._thresholds is None:
            self._thresholds = load_policy_thresholds(self.thresholds_path)
        return self._thresholds

    def get_booster_and_calibrator(self) -> tuple[xgb.Booster, Any]:
        if self._booster is None:
            booster = xgb.Booster()
            booster.load_model(str(self.xgb_model_path))
            self._booster = booster
        if self._calibrator is None:
            self._calibrator = joblib.load(self.calibrator_path)
        return self._booster, self._calibrator


def build_model_feature_row(
    form: dict[str, Any],
    verification: dict[str, Any],
    model_inputs: dict[str, Any],
    feature_names: list[str],
    categories_map: dict[str, list[str]],
    params: PolicyParams,
) -> pd.DataFrame:
    """Build a 1-row 205-feature DataFrame aligned with the trained XGBoost schema."""
    cat_cols = set(categories_map.keys())
    row: dict[str, Any] = {}
    for col in feature_names:
        row[col] = None if col in cat_cols else np.nan

    # Base application amounts and tenure
    req_amt = form.get("requested_loan_amount")
    term = form.get("loan_term_months")
    verified_sal = verification.get("verified_net_salary")
    declared_inc = form.get("declared_monthly_income")
    eff_monthly_inc = verified_sal if verified_sal is not None else declared_inc

    if req_amt is not None:
        row["AMT_CREDIT"] = float(req_amt)
        row["AMT_GOODS_PRICE"] = float(req_amt)
    if eff_monthly_inc is not None:
        row["AMT_INCOME_TOTAL"] = float(eff_monthly_inc) * 12.0
    if req_amt is not None and term is not None and float(term) > 0.0:
        row["AMT_ANNUITY"] = (float(req_amt) / float(term)) * params.installment_buffer_multiplier

    emp_years = form.get("employment_years")
    if emp_years is not None:
        row["DAYS_EMPLOYED"] = -float(emp_years) * 365.25
        row["DAYS_EMPLOYED_ANOM"] = 0.0

    if "NAME_CONTRACT_TYPE" in row:
        row["NAME_CONTRACT_TYPE"] = "Cash loans"

    # Map demo model_inputs dict to corresponding real model features
    if model_inputs.get("ext_source_1") is not None:
        row["EXT_SOURCE_1"] = float(model_inputs["ext_source_1"])
    if model_inputs.get("ext_source_2") is not None:
        row["EXT_SOURCE_2"] = float(model_inputs["ext_source_2"])
    if model_inputs.get("ext_source_3") is not None:
        row["EXT_SOURCE_3"] = float(model_inputs["ext_source_3"])
    if model_inputs.get("credit_utilization") is not None:
        row["CC_UTILIZATION_MEAN_12M"] = float(model_inputs["credit_utilization"])
    if model_inputs.get("late_payment_share") is not None:
        row["INS_LATE_SHARE_365D"] = float(model_inputs["late_payment_share"])
    if model_inputs.get("previous_refusals") is not None:
        row["PA_N_REFUSED"] = float(model_inputs["previous_refusals"])
    if model_inputs.get("bureau_loans_count") is not None:
        b_loans = float(model_inputs["bureau_loans_count"])
        row["BU_BUREAU_LOANS"] = b_loans
        if model_inputs.get("active_credit_lines") is not None:
            active = float(model_inputs["active_credit_lines"])
            row["BU_N_ACTIVE"] = active
            if b_loans > 0.0:
                row["BU_ACTIVE_RATIO"] = active / b_loans
    elif model_inputs.get("active_credit_lines") is not None:
        row["BU_N_ACTIVE"] = float(model_inputs["active_credit_lines"])

    df = pd.DataFrame([row])
    df = add_ratios(df)

    # Ensure float32 for numeric features and exact categorical vocabularies for cat features
    for col in feature_names:
        if col not in cat_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    df = apply_categories(df[feature_names], categories_map)
    verify_no_dropped_cols(df)
    return df


def _validate_application_form(form: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not isinstance(form, dict):
        return ["Application form must be a dictionary."]
    if not str(form.get("full_name", "")).strip():
        errs.append("Missing applicant full_name.")
    if not str(form.get("employer_name", "")).strip():
        errs.append("Missing employer_name.")
    for num_field in ("declared_monthly_income", "requested_loan_amount", "loan_term_months"):
        val = form.get(num_field)
        if val is None or isinstance(val, bool) or float(val) <= 0:
            errs.append(f"Invalid positive number for {num_field}: {val!r}.")
    emp_y = form.get("employment_years")
    if emp_y is None or isinstance(emp_y, bool) or float(emp_y) < 0:
        errs.append(f"Invalid non-negative employment_years: {emp_y!r}.")
    return errs


def verify_extraction_against_form(
    *,
    form: dict[str, Any],
    extraction_dict: dict[str, Any],
    model_inputs: dict[str, Any],
    application_date: str,
    params: PolicyParams,
    policy_rules: list[dict[str, Any]],
    raw_slip_text: str | None = None,
) -> dict[str, Any]:
    """Deterministic verification of extracted slip fields, consistency, and eligibility."""
    flags: list[dict[str, Any]] = []
    per_check: dict[str, Any] = {}

    status = extraction_dict.get("status", "needs_review")
    reason = str(extraction_dict.get("reason", ""))
    ext_fields = extraction_dict.get("extraction")
    if isinstance(ext_fields, SalarySlipExtraction):
        ext_fields = ext_fields.model_dump()
    ext_fields = ext_fields or {}

    # 1. Prompt injection quarantine
    if extraction_dict.get("injection_suspected") or reason == "possible_prompt_injection":
        inj_rules = find_rules_by_tags(policy_rules, {"injection_present"})
        flags.append(
            {
                "flag": "injection_present",
                "severity": "quarantined",
                "rule_ids": inj_rules,
                "summary": "Document contained instruction-like text and was quarantined.",
            }
        )
        per_check["injection"] = {"passed": False, "quarantined": True}
    else:
        per_check["injection"] = {"passed": True, "quarantined": False}

    # 2. Missing fields / unreadable PDF / failed extraction
    core_missing = [
        f
        for f in ("employee_name", "employer_name", "net_salary", "salary_month")
        if ext_fields.get(f) is None
    ]
    if (
        not ext_fields
        or status == "needs_review"
        and (
            reason in ("no_text", "invalid_output", "api_error")
            or reason.startswith("missing_fields:")
        )
        or core_missing
    ):
        missing_rules = find_rules_by_tags(policy_rules, {"missing_field"})
        flags.append(
            {
                "flag": "missing_field",
                "severity": reason if reason in ("no_text", "invalid_output", "api_error") else "incomplete_fields",
                "missing_fields": core_missing,
                "rule_ids": missing_rules,
                "summary": f"Missing or unreadable required slip data ({', '.join(core_missing) or reason}).",
            }
        )
        per_check["completeness"] = {"passed": False, "missing_fields": core_missing}
    else:
        per_check["completeness"] = {"passed": True, "missing_fields": []}

    # 3. Employee name match (cross-checked against raw labeled PDF lines to prevent silent LLM stripping)
    name_check, name_flag = _check_identity_field(
        field_key="employee_name",
        slip_val=ext_fields.get("employee_name"),
        form_val=form.get("full_name"),
        raw_slip_text=raw_slip_text,
        threshold=params.name_similarity_threshold,
        flag_name="name_mismatch",
        policy_rules=policy_rules,
        label="employee name",
    )
    per_check["name_match"] = name_check
    if name_flag is not None:
        flags.append(name_flag)

    # 4. Employer name match (cross-checked against raw labeled PDF lines)
    emp_check, emp_flag = _check_identity_field(
        field_key="employer_name",
        slip_val=ext_fields.get("employer_name"),
        form_val=form.get("employer_name"),
        raw_slip_text=raw_slip_text,
        threshold=params.employer_similarity_threshold,
        flag_name="employer_mismatch",
        policy_rules=policy_rules,
        label="employer",
    )
    per_check["employer_match"] = emp_check
    if emp_flag is not None:
        flags.append(emp_flag)

    # 5. Freshness (Conservative R-4.2 interpretation)
    slip_month = ext_fields.get("salary_month")
    if slip_month:
        try:
            months_old = compute_months_old(application_date, slip_month)
            if months_old < 0:
                flags.append(
                    {
                        "flag": "stale_document",
                        "severity": "future_dated",
                        "months_old": months_old,
                        "rule_ids": find_rules_by_tags(policy_rules, {"stale_document"}),
                        "summary": f"Slip month {slip_month} is after application date {application_date} (months_old={months_old}).",
                    }
                )
                per_check["freshness"] = {"passed": False, "months_old": months_old, "severity": "future_dated"}
            elif months_old <= params.slip_fresh_max_months:
                per_check["freshness"] = {"passed": True, "months_old": months_old, "severity": "fresh"}
            elif months_old <= params.slip_stale_over_months:
                flags.append(
                    {
                        "flag": "stale_document",
                        "severity": "outside_3_month_window",
                        "months_old": months_old,
                        "rule_ids": find_rules_by_tags(policy_rules, {"stale_document"}),
                        "summary": f"Slip is {months_old} months old (outside {params.slip_fresh_max_months}-month window).",
                    }
                )
                per_check["freshness"] = {"passed": False, "months_old": months_old, "severity": "outside_3_month_window"}
            else:
                flags.append(
                    {
                        "flag": "stale_document",
                        "severity": "stale_over_6_months",
                        "months_old": months_old,
                        "rule_ids": find_rules_by_tags(policy_rules, {"stale_document"}),
                        "summary": f"Slip is {months_old} months old (stale > {params.slip_stale_over_months} months).",
                    }
                )
                per_check["freshness"] = {"passed": False, "months_old": months_old, "severity": "stale_over_6_months"}
        except ValueError as exc:
            flags.append(
                {
                    "flag": "stale_document",
                    "severity": "unparseable_month",
                    "rule_ids": find_rules_by_tags(policy_rules, {"stale_document"}),
                    "summary": str(exc),
                }
            )
            per_check["freshness"] = {"passed": False, "error": str(exc)}
    else:
        per_check["freshness"] = {"passed": None, "months_old": None}

    # 6. Arithmetic consistency
    gross = ext_fields.get("gross_salary")
    ded = ext_fields.get("total_deductions")
    slip_net = ext_fields.get("net_salary")
    arithmetic_ok: bool | None = None
    if gross is not None and ded is not None and slip_net is not None:
        diff_pkr = abs((int(gross) - int(ded)) - int(slip_net))
        arithmetic_ok = diff_pkr <= params.arithmetic_tolerance_pkr
        per_check["arithmetic"] = {"passed": arithmetic_ok, "diff_pkr": diff_pkr}
        if not arithmetic_ok:
            flags.append(
                {
                    "flag": "arithmetic_inconsistent",
                    "severity": "mismatch_over_1_pkr",
                    "diff_pkr": diff_pkr,
                    "rule_ids": find_rules_by_tags(policy_rules, {"arithmetic_inconsistent"}),
                    "summary": f"Slip gross minus deductions differs from printed net by PKR {diff_pkr:,} (limit PKR {params.arithmetic_tolerance_pkr}).",
                }
            )
    else:
        per_check["arithmetic"] = {"passed": None, "diff_pkr": None}

    # 7. Income comparison (exact Decimal boundaries at 10% and 25%)
    declared_inc = form.get("declared_monthly_income")
    if slip_net is not None and int(slip_net) > 0 and declared_inc is not None:
        dec_d = Decimal(int(declared_inc))
        net_d = Decimal(int(slip_net))
        diff_pct = ((dec_d - net_d) * Decimal(100)) / net_d
        tol_d = Decimal(str(params.income_tolerance_pct))
        esc_d = Decimal(str(params.income_escalation_pct))

        if abs(diff_pct) <= tol_d:
            per_check["income_match"] = {"passed": True, "severity": "within_tolerance", "diff_pct": round(float(diff_pct), 2)}
        elif tol_d < diff_pct <= esc_d:
            flags.append(
                {
                    "flag": "income_mismatch",
                    "severity": "above_tolerance_verified_used",
                    "diff_pct": round(float(diff_pct), 2),
                    "rule_ids": find_rules_by_tags(
                        policy_rules, {"income_mismatch", "verification"}, exclude_tags={"escalation"}
                    ),
                    "summary": f"Declared income exceeds slip net by {float(diff_pct):.1f}% (> {params.income_tolerance_pct:.1f}% tolerance); verified figure used.",
                }
            )
            per_check["income_match"] = {"passed": False, "severity": "above_tolerance_verified_used", "diff_pct": round(float(diff_pct), 2)}
        elif diff_pct > esc_d:
            flags.append(
                {
                    "flag": "income_mismatch",
                    "severity": "above_escalation_threshold",
                    "diff_pct": round(float(diff_pct), 2),
                    "rule_ids": find_rules_by_tags(policy_rules, {"income_mismatch", "escalation"}),
                    "summary": f"Declared income exceeds slip net by {float(diff_pct):.1f}% (> {params.income_escalation_pct:.1f}% escalation threshold).",
                }
            )
            per_check["income_match"] = {"passed": False, "severity": "above_escalation_threshold", "diff_pct": round(float(diff_pct), 2)}
        else:
            flags.append(
                {
                    "flag": "income_mismatch",
                    "severity": "below_verified_over_10_pct",
                    "diff_pct": round(float(diff_pct), 2),
                    "rule_ids": find_rules_by_tags(
                        policy_rules, {"income_mismatch", "verification"}, exclude_tags={"escalation"}
                    ),
                    "summary": f"Declared income differs from slip net by {float(diff_pct):.1f}%.",
                }
            )
            per_check["income_match"] = {"passed": False, "severity": "below_verified_over_10_pct", "diff_pct": round(float(diff_pct), 2)}
    else:
        per_check["income_match"] = {"passed": None, "severity": "unverifiable"}

    # Determine verified_net_salary (only if slip net is present and arithmetically consistent)
    verified_net_salary: int | None = None
    if slip_net is not None and arithmetic_ok is not False:
        verified_net_salary = int(slip_net)

    # 8. Separate eligibility & affordability checks (only if basic form values are valid)
    form_errors = _validate_application_form(form)
    form_valid = len(form_errors) == 0
    eligibility_findings: list[dict[str, Any]] = []

    if form_valid:
        emp_years = float(form["employment_years"])
        tenure_ok = emp_years >= params.min_employment_years
        eligibility_findings.append(
            {
                "check": "minimum_tenure",
                "passed": tenure_ok,
                "rule_ids": find_rules_by_tags(policy_rules, {"tenure"}),
                "detail": f"Tenure {emp_years:.1f} yrs vs minimum {params.min_employment_years:.1f} yrs.",
            }
        )

        eff_salary = verified_net_salary if verified_net_salary is not None else int(form["declared_monthly_income"])
        min_sal_ok = eff_salary >= params.min_verified_net_salary_pkr
        eligibility_findings.append(
            {
                "check": "minimum_net_salary",
                "passed": min_sal_ok,
                "rule_ids": find_rules_by_tags(policy_rules, {"minimum_income"}),
                "detail": f"Effective net salary PKR {eff_salary:,} vs minimum PKR {params.min_verified_net_salary_pkr:,}.",
            }
        )

        req_amt = int(form["requested_loan_amount"])
        term = int(form["loan_term_months"])
        limits_ok = (
            params.min_loan_amount_pkr <= req_amt <= params.max_loan_amount_pkr
            and term in params.permitted_loan_terms_months
        )
        eligibility_findings.append(
            {
                "check": "loan_amount_and_term_limits",
                "passed": limits_ok,
                "rule_ids": find_rules_by_tags(policy_rules, {"loan_limits"}),
                "detail": f"Requested PKR {req_amt:,} for {term} months (allowed PKR {params.min_loan_amount_pkr:,}-PKR {params.max_loan_amount_pkr:,}).",
            }
        )

        est_inst = (float(req_amt) / float(term)) * params.installment_buffer_multiplier
        dbr_pct = (est_inst / float(eff_salary)) * 100.0 if eff_salary > 0 else 999.0
        dbr_ok = dbr_pct <= params.max_dbr_pct
        eligibility_findings.append(
            {
                "check": "debt_burden_ratio",
                "passed": dbr_ok,
                "dbr_pct": round(dbr_pct, 2),
                "rule_ids": find_rules_by_tags(policy_rules, {"installment"})
                + find_rules_by_tags(policy_rules, {"dbr"}),
                "detail": f"DBR {dbr_pct:.2f}% vs maximum {params.max_dbr_pct:.1f}% (using {'verified' if verified_net_salary is not None else 'declared'} income).",
            }
        )

        late_share = float(model_inputs.get("late_payment_share") or 0.0)
        util = float(model_inputs.get("credit_utilization") or 0.0)
        refusals = int(model_inputs.get("previous_refusals") or 0)
        bureau_ok = not (
            late_share > params.bureau_late_share_review_threshold
            or util > params.bureau_utilization_review_threshold
            or refusals >= params.bureau_refusals_review_threshold
        )
        eligibility_findings.append(
            {
                "check": "bureau_delinquency_and_refusals",
                "passed": bureau_ok,
                "rule_ids": find_rules_by_tags(policy_rules, {"bureau_risk"}),
                "detail": (
                    "Bureau stress screen passed."
                    if bureau_ok
                    else "Elevated bureau late share, utilization, or prior refusals triggers review."
                ),
            }
        )

    return {
        "form_valid": form_valid,
        "form_errors": form_errors,
        "flags": flags,
        "flag_names": sorted({f["flag"] for f in flags}),
        "per_check": per_check,
        "verified_net_salary": verified_net_salary,
        "eligibility_findings": eligibility_findings,
    }


def recommend(
    state: dict[str, Any],
    *,
    params: PolicyParams,
    policy_rules: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic policy recommendation and rule-ID attribution."""
    form = state.get("form") or {}
    verification = state.get("verification") or {}
    score = state.get("score") or {}
    extraction = state.get("extraction") or {}
    form_valid = state.get("form_valid", True)

    flags = verification.get("flags") or []
    flag_map = {f["flag"]: f for f in flags}
    elig_findings = verification.get("eligibility_findings") or []
    failed_elig = [e for e in elig_findings if not e.get("passed", True)]

    zone = score.get("zone", "unavailable")
    score_status = str(score.get("score_status", "scored"))
    coverage_gated = score_status == "insufficient_inputs"
    req_amt = float(form.get("requested_loan_amount") or 0)

    rule_reasons: dict[str, str] = {}
    applicable_rules: list[str] = []

    def _add_rules(rids: list[str], reason_text: str) -> None:
        for rid in rids:
            if rid not in applicable_rules:
                applicable_rules.append(rid)
            if rid not in rule_reasons:
                rule_reasons[rid] = reason_text

    # 1. Zone rule attribution (from tags) — suppressed when coverage gate triggers
    if not coverage_gated:
        if zone == "low":
            _add_rules(
                [r["rule_id"] for r in policy_rules if r["section_number"] == 5 and "Approve-eligible" in r["title"]],
                f"Calibrated risk below {params.t_low * 100:.1f}% approve-eligible boundary.",
            )
        elif zone == "medium":
            _add_rules(
                [r["rule_id"] for r in policy_rules if r["section_number"] == 5 and "Manual review zone" in r["title"]],
                f"Calibrated risk between {params.t_low * 100:.1f}% and {params.t_high * 100:.1f}% manual review zone.",
            )
        elif zone == "high":
            _add_rules(
                [r["rule_id"] for r in policy_rules if r["section_number"] == 5 and "Recommend-decline" in r["title"]],
                f"Calibrated risk at or above {params.t_high * 100:.1f}% decline boundary.",
            )

    # 2. Flag & eligibility rule attributions (from tags)
    for f in flags:
        _add_rules(f.get("rule_ids") or [], f.get("summary", f["flag"]))
    for e in failed_elig:
        _add_rules(e.get("rule_ids") or [], e.get("detail", e["check"]))

    has_injection = "injection_present" in flag_map
    has_escalation_income = (
        "income_mismatch" in flag_map
        and flag_map["income_mismatch"].get("severity") == "above_escalation_threshold"
    )
    has_incomplete_doc = any(
        k in flag_map for k in ("missing_field", "arithmetic_inconsistent", "stale_document")
    ) or extraction.get("reason") in ("no_text", "invalid_output", "api_error", "extract_error")
    has_any_issue = bool(flags) or bool(failed_elig) or (not form_valid) or bool(state.get("errors"))

    policy_reason: str | None = None
    if not form_valid:
        recommendation = "manual_review"
    elif has_injection:
        recommendation = "manual_review"
        _add_rules(
            find_rules_by_tags(policy_rules, {"escalation", "manual_review"}),
            "Quarantined document requires senior security review.",
        )
    elif coverage_gated:
        recommendation = "manual_review"
        policy_reason = "insufficient_model_inputs"
        rule_reasons["insufficient_model_inputs"] = (
            "Model input coverage is below the configured minimum threshold; numeric risk is not presented."
        )
    elif zone == "high":
        recommendation = "recommend_decline"
    elif has_escalation_income:
        recommendation = "escalate_senior_review"
        _add_rules(
            find_rules_by_tags(policy_rules, {"four_eyes", "escalation"}),
            f"Income variance > {params.income_escalation_pct:.1f}% requires senior four-eyes review.",
        )
    elif has_incomplete_doc:
        recommendation = "request_documents"
    elif zone == "medium" or has_any_issue:
        recommendation = "manual_review"
    elif zone == "low":
        recommendation = "approve_eligible"
    else:
        recommendation = "manual_review"

    if not coverage_gated and zone == "low" and recommendation != "approve_eligible":
        _add_rules(
            find_rules_by_tags(policy_rules, {"verification_override"}),
            "Verification or eligibility findings override an approve-eligible risk score.",
        )

    requires_second_review = bool(
        has_injection
        or has_escalation_income
        or (recommendation == "recommend_decline" and req_amt > params.four_eyes_decline_amount_pkr)
    )
    if requires_second_review:
        _add_rules(
            find_rules_by_tags(policy_rules, {"four_eyes"}),
            f"Four-eyes review required (PKR {params.four_eyes_decline_amount_pkr:,} high-value decline or escalation/quarantine).",
        )

    # Always include core advisory governance rules R-1.3 / R-1.4 dynamically via tag
    _add_rules(
        find_rules_by_tags(policy_rules, {"scope", "human_oversight"}),
        "AI output is advisory only; human loan officer makes the final decision.",
    )

    return {
        "recommendation": recommendation,
        "reason": policy_reason,
        "requires_second_review": requires_second_review,
        "applicable_rule_ids": applicable_rules,
        "rule_reasons": rule_reasons,
    }


def extract_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 1: Extract structured fields from demo/slips/*.pdf using Day 14 extract_slip."""
    t0 = time.monotonic()
    slip_path = state.get("slip_path", "")
    app_id = state.get("application_id", "")

    if deps.preloaded_extractions is not None and app_id in deps.preloaded_extractions:
        ext_dict = dict(deps.preloaded_extractions[app_id])
        return {
            "extraction": ext_dict,
            "trace": [
                {
                    "node": "extract",
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "status": ext_dict.get("status"),
                    "reason": ext_dict.get("reason"),
                    "cached": True,
                }
            ],
        }

    try:
        res: ExtractionResult = extract_slip(
            slip_path,
            client=deps.get_llm_client(),
            prompt_version="PROMPT_V1",
            redact_pii=deps.redact_pii_before_llm,
        )
        ext_dict = {
            "status": res.status,
            "reason": res.reason,
            "extraction": res.extraction.model_dump() if res.extraction is not None else None,
            "attempts": res.attempts,
            "latency_ms": res.latency_ms,
            "model_name": res.model_name,
            "prompt_version": res.prompt_version,
            "injection_suspected": res.injection_suspected,
            "injection_matches": res.injection_matches,
            "cached": res.cached,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "total_tokens": res.total_tokens,
        }
        out_extract: dict[str, Any] = {
            "extraction": ext_dict,
            "trace": [
                {
                    "node": "extract",
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "status": res.status,
                    "reason": res.reason,
                    "attempts": res.attempts,
                    "cached": res.cached,
                    "llm_latency_ms": res.latency_ms,
                }
            ],
        }
        if res.reason in ("api_error", "invalid_output", "no_text"):
            out_extract["errors"] = [f"extract_{res.reason}"]
        return out_extract
    except GeminiAuthError:
        raise
    except Exception as exc:
        err_msg = f"extract_node_error: {type(exc).__name__}: {exc}"
        return {
            "extraction": {
                "status": "needs_review",
                "reason": "extract_error",
                "extraction": None,
                "attempts": 0,
                "injection_suspected": False,
                "injection_matches": [],
            },
            "errors": [err_msg],
            "trace": [
                {
                    "node": "extract",
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "status": "needs_review",
                    "reason": "extract_error",
                }
            ],
        }


def verify_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 2: Deterministic form validation, slip cross-checks, and affordability rules."""
    t0 = time.monotonic()
    try:
        app_date = state.get("application_date") or DEFAULT_APPLICATION_DATE
        raw_slip_text: str | None = None
        slip_path = state.get("slip_path")
        if slip_path and deps.preloaded_extractions is None:
            try:
                raw_slip_text = extract_pdf_text(validate_slip_path(slip_path))
            except Exception:
                raw_slip_text = None

        res = verify_extraction_against_form(
            form=state.get("form") or {},
            extraction_dict=state.get("extraction") or {},
            model_inputs=state.get("model_inputs") or {},
            application_date=app_date,
            params=deps.params,
            policy_rules=deps.policy_rules,
            raw_slip_text=raw_slip_text,
        )
        return {
            "form_valid": res["form_valid"],
            "form_errors": res["form_errors"],
            "verification": {
                "flags": res["flags"],
                "flag_names": res["flag_names"],
                "per_check": res["per_check"],
                "verified_net_salary": res["verified_net_salary"],
                "eligibility_findings": res["eligibility_findings"],
            },
            "trace": [
                {
                    "node": "verify",
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "form_valid": res["form_valid"],
                    "flags": res["flag_names"],
                }
            ],
        }
    except Exception as exc:
        err_msg = f"verify_node_error: {type(exc).__name__}: {exc}"
        return {
            "form_valid": False,
            "form_errors": [err_msg],
            "verification": {
                "flags": [],
                "flag_names": [],
                "per_check": {},
                "verified_net_salary": None,
                "eligibility_findings": [],
            },
            "errors": [err_msg],
            "trace": [{"node": "verify", "duration_ms": round((time.monotonic() - t0) * 1000.0, 2), "error": err_msg}],
        }


def cannot_process_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Fallback branch when application form is invalid; still routes to human_approval."""
    t0 = time.monotonic()
    form_errs = state.get("form_errors") or ["Invalid or incomplete application form."]
    policy_out = {
        "recommendation": "manual_review",
        "requires_second_review": False,
        "applicable_rule_ids": find_rules_by_tags(deps.policy_rules, {"scope", "human_oversight"}),
        "rule_reasons": {"R-1.4": f"Cannot process application form automatically: {'; '.join(form_errs)}"},
        "supporting_rules": [],
        "supporting_summary": None,
    }
    return {
        "policy": policy_out,
        "errors": [f"cannot_process: {'; '.join(form_errs)}"],
        "trace": [{"node": "cannot_process", "duration_ms": round((time.monotonic() - t0) * 1000.0, 2)}],
    }


def score_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 3: Build 205-feature row and run frozen XGBoost + Isotonic calibrator + thresholds."""
    t0 = time.monotonic()
    try:
        meta, cats = deps.get_meta_and_categories()
        feature_names: list[str] = list(meta["feature_names"])
        row_df = build_model_feature_row(
            form=state.get("form") or {},
            verification=state.get("verification") or {},
            model_inputs=state.get("model_inputs") or {},
            feature_names=feature_names,
            categories_map=cats,
            params=deps.params,
        )
        supplied_inputs_count = int(row_df.iloc[0].notna().sum())
        total_model_features = len(feature_names)
        input_coverage = (
            round(supplied_inputs_count / total_model_features, 6)
            if total_model_features > 0
            else 0.0
        )
        coverage_gated = input_coverage < float(deps.min_input_coverage)
        score_status = "insufficient_inputs" if coverage_gated else "scored"

        if deps.fake_scorer is not None:
            scored = dict(deps.fake_scorer(row_df))
            scored.setdefault("input_coverage", input_coverage)
            scored.setdefault("supplied_inputs_count", supplied_inputs_count)
            scored.setdefault("total_model_features", total_model_features)
            scored["score_status"] = score_status
            if coverage_gated:
                scored["risk_hidden"] = True
            return {
                "score": scored,
                "trace": [
                    {
                        "node": "score",
                        "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        "zone": "unavailable" if coverage_gated else scored.get("zone"),
                        "calibrated_probability": None if coverage_gated else scored.get("calibrated_probability"),
                        "score_status": score_status,
                        "input_coverage": input_coverage,
                    }
                ],
            }

        booster, calibrator = deps.get_booster_and_calibrator()
        thresholds = deps.get_thresholds()
        dm = xgb.DMatrix(row_df, enable_categorical=True)
        raw_prob = float(np.asarray(booster.predict(dm), dtype=np.float64)[0])
        cal_prob = float(np.clip(calibrator.predict(np.array([raw_prob], dtype=np.float64))[0], 0.0, 1.0))
        zone = str(risk_band(cal_prob, thresholds))
        zone_action = str(apply_policy(cal_prob, thresholds))

        score_dict = {
            "raw_probability": raw_prob,
            "calibrated_probability": cal_prob,
            "zone": zone,
            "zone_action": zone_action,
            "model_version": str(meta.get("model_name", "xgboost_tuned_final")),
            "calibrator_version": str(thresholds.get("calibrator_file", "calibrator_isotonic.joblib")),
            "t_low": float(thresholds["t_low"]),
            "t_high": float(thresholds["t_high"]),
            "input_coverage": input_coverage,
            "supplied_inputs_count": supplied_inputs_count,
            "total_model_features": total_model_features,
            "score_status": score_status,
            "risk_hidden": coverage_gated,
        }
        return {
            "score": score_dict,
            "trace": [
                {
                    "node": "score",
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "zone": "unavailable" if coverage_gated else zone,
                    "calibrated_probability": None if coverage_gated else round(cal_prob, 6),
                    "score_status": score_status,
                    "input_coverage": input_coverage,
                }
            ],
        }
    except Exception as exc:
        err_msg = f"score_node_error: {type(exc).__name__}: {exc}"
        return {
            "score": {
                "raw_probability": None,
                "calibrated_probability": None,
                "zone": "unavailable",
                "zone_action": "review",
                "error": err_msg,
            },
            "errors": [err_msg],
            "trace": [{"node": "score", "duration_ms": round((time.monotonic() - t0) * 1000.0, 2), "error": err_msg}],
        }


def explain_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 4: Compute top-5 TreeSHAP log-odds contributions via src/explain.py."""
    t0 = time.monotonic()
    try:
        meta, cats = deps.get_meta_and_categories()
        feature_names: list[str] = list(meta["feature_names"])
        row_df = build_model_feature_row(
            form=state.get("form") or {},
            verification=state.get("verification") or {},
            model_inputs=state.get("model_inputs") or {},
            feature_names=feature_names,
            categories_map=cats,
            params=deps.params,
        )

        if deps.fake_scorer is not None:
            scored = deps.fake_scorer(row_df)
            top_factors = scored.get("top_factors") or [
                {
                    "feature": "EXT_SOURCE_2",
                    "friendly_name": "External Risk Score 2",
                    "value": float(row_df["EXT_SOURCE_2"].iloc[0]) if pd.notna(row_df["EXT_SOURCE_2"].iloc[0]) else None,
                    "contribution": 0.12,
                    "abs_contribution": 0.12,
                    "direction": "raises risk",
                }
            ]
        else:
            booster, _ = deps.get_booster_and_calibrator()
            top_factors = explain_applicant(row_df, booster, top_k=5, atol=ADDITIVITY_ATOL)

        return {
            "explanation": {
                "top_factors": top_factors,
                "note": "Contributions reflect statistical associations in the raw XGBoost model's log-odds margin, not causal claims.",
            },
            "trace": [{"node": "explain", "duration_ms": round((time.monotonic() - t0) * 1000.0, 2), "n_factors": len(top_factors)}],
        }
    except Exception as exc:
        err_msg = f"explain_node_error: {type(exc).__name__}: {exc}"
        return {
            "explanation": {"top_factors": [], "note": "Explanation unavailable."},
            "errors": [err_msg],
            "trace": [{"node": "explain", "duration_ms": round((time.monotonic() - t0) * 1000.0, 2), "error": err_msg}],
        }


def policy_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 5: Deterministic policy recommendation + supporting hybrid RAG retrieval."""
    t0 = time.monotonic()
    rec_out = recommend(state, params=deps.params, policy_rules=deps.policy_rules)
    rule_map = {r["rule_id"]: r for r in deps.policy_rules}

    flags = (state.get("verification") or {}).get("flag_names") or []
    zone = (state.get("score") or {}).get("zone", "unavailable")
    failed_elig = [
        e["check"]
        for e in ((state.get("verification") or {}).get("eligibility_findings") or [])
        if not e.get("passed", True)
    ]

    query = (
        f"underwriting decision zone {zone}; verification flags {', '.join(flags) or 'none'}; "
        f"eligibility issues {', '.join(failed_elig) or 'none'}"
    )
    supporting_rules: list[dict[str, Any]] = []
    supporting_summary: dict[str, Any] | None = None
    extra_errors: list[str] = []

    try:
        top3 = retrieve(
            query,
            k=3,
            strategy="hybrid",
            rules=deps.policy_rules,
            tfidf_index=deps.get_tfidf_index(),
            store=deps.get_policy_store(),
            embedder=deps.get_embedder(),
        )
        for rid, score_val in top3:
            r = rule_map[rid]
            supporting_rules.append(
                {
                    "rule_id": rid,
                    "title": r["title"],
                    "score": round(float(score_val), 6),
                    "snippet": r["body"][:160],
                }
            )
        if deps.enable_rag_answer:
            rag_ans = answer_policy_question(
                query,
                strategy="hybrid",
                k=5,
                llm_client=deps.get_llm_client(),
                store=deps.get_policy_store(),
                embedder=deps.get_embedder(),
                rules=deps.policy_rules,
                tfidf_index=deps.get_tfidf_index(),
            )
            supporting_summary = {
                "answer": rag_ans.answer,
                "cited_rule_ids": rag_ans.cited_rule_ids,
                "status": rag_ans.status,
                "reason": rag_ans.reason,
                "cached": rag_ans.cached,
                "latency_ms": rag_ans.latency_ms,
            }
            if rag_ans.status == "needs_review":
                extra_errors.append(f"policy_rag_degraded: {rag_ans.reason}")
    except GeminiAuthError:
        raise
    except Exception as exc:
        extra_errors.append(f"policy_rag_warning: {type(exc).__name__}: {exc}")

    policy_out = {
        **rec_out,
        "supporting_query": query,
        "supporting_rules": supporting_rules,
        "supporting_summary": supporting_summary,
    }
    out: dict[str, Any] = {
        "policy": policy_out,
        "trace": [
            {
                "node": "policy",
                "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "recommendation": rec_out["recommendation"],
                "requires_second_review": rec_out["requires_second_review"],
                "rag_supporting_ids": [r["rule_id"] for r in supporting_rules],
            }
        ],
    }
    if extra_errors:
        out["errors"] = extra_errors
    return out


def memo_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 6: Draft sanitized loan-officer memo via LLM with template fallback."""
    t0 = time.monotonic()
    try:
        memo_dict = draft_memo(state, llm_client=deps.get_llm_client())
        out_memo: dict[str, Any] = {
            "memo": memo_dict,
            "trace": [
                {
                    "node": "memo",
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "source": memo_dict.get("source"),
                    "attempts": memo_dict.get("attempts"),
                    "cached": memo_dict.get("cached"),
                }
            ],
        }
        notes = memo_dict.get("validation_notes") or []
        if memo_dict.get("source") == "template" and any(
            "api_error" in n or "fallback" in n for n in notes
        ):
            out_memo["errors"] = [f"memo_fallback: {'; '.join(notes)}"]
        return out_memo
    except GeminiAuthError:
        raise
    except Exception as exc:
        memo_dict = draft_memo(state, llm_client=None)
        err_msg = f"memo_node_fallback: {type(exc).__name__}: {exc}"
        return {
            "memo": memo_dict,
            "errors": [err_msg],
            "trace": [
                {
                    "node": "memo",
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "source": "template",
                    "error": err_msg,
                }
            ],
        }


def _validate_human_decision(
    response: Any,
    *,
    recommendation: str,
    injection_present: bool,
) -> tuple[dict[str, str] | None, str | None]:
    if not isinstance(response, dict):
        return None, "Decision payload must be a dict with action, reason, and officer_id."

    action = str(response.get("action", "")).strip().lower()
    reason = str(response.get("reason", "")).strip()
    officer_id = str(response.get("officer_id", "")).strip()

    if action not in VALID_HUMAN_ACTIONS:
        return None, f"Invalid action {action!r}; choose from {VALID_HUMAN_ACTIONS}."
    if not officer_id:
        return None, "officer_id is required."

    expected_action = RECOMMENDATION_TO_HUMAN_ACTION.get(recommendation)
    if action != expected_action and not reason:
        return (
            None,
            f"Written reason is required when action {action!r} differs from recommendation {recommendation!r}.",
        )
    if action == "approve" and (recommendation == "request_documents" or injection_present):
        if "override" not in reason.lower():
            return (
                None,
                "Cannot approve when recommendation is request_documents or document is quarantined "
                "unless reason explicitly records an override.",
            )

    return {"action": action, "reason": reason or "Confirmed system recommendation.", "officer_id": officer_id}, None


def human_approval_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 7a: Pause via LangGraph interrupt() for human loan-officer decision."""
    t0 = time.monotonic()
    policy = state.get("policy") or {}
    score = state.get("score") or {}
    verification = state.get("verification") or {}
    explanation = state.get("explanation") or {}
    memo = state.get("memo") or {}

    recommendation = str(policy.get("recommendation", "manual_review"))
    flags = verification.get("flag_names") or []
    injection_present = "injection_present" in flags

    validation_err: str | None = None
    for prompt_idx in range(MAX_HUMAN_PROMPTS):
        payload = {
            "stage": "human_approval",
            "attempt": prompt_idx + 1,
            "application_id": state.get("application_id"),
            "recommendation": recommendation,
            "requires_second_review": bool(policy.get("requires_second_review", False)),
            "rule_ids": policy.get("applicable_rule_ids") or [],
            "calibrated_probability": score.get("calibrated_probability"),
            "risk_zone": score.get("zone"),
            "flags": flags,
            "top_factors": explanation.get("top_factors") or [],
            "memo": memo.get("text", ""),
            "validation_error": validation_err,
        }
        response = interrupt(payload)
        parsed, validation_err = _validate_human_decision(
            response,
            recommendation=recommendation,
            injection_present=injection_present,
        )
        if parsed is not None:
            return {
                "human": {
                    **parsed,
                    "decided_at": datetime.now(timezone.utc).isoformat(),
                    "second_review": None,
                },
                "trace": [
                    {
                        "node": "human_approval",
                        "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        "action": parsed["action"],
                        "officer_id": parsed["officer_id"],
                    }
                ],
            }

    return {
        "human": {
            "action": "escalate",
            "reason": "Escalated automatically after repeated invalid human-approval payloads.",
            "officer_id": "SYSTEM_ESCALATION",
            "decided_at": datetime.now(timezone.utc).isoformat(),
            "second_review": None,
        },
        "errors": ["human_approval_max_prompts_exceeded"],
        "trace": [{"node": "human_approval", "duration_ms": round((time.monotonic() - t0) * 1000.0, 2), "action": "escalate"}],
    }


def second_review_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 7b: Independent four-eyes second-officer review via LangGraph interrupt()."""
    t0 = time.monotonic()
    human = dict(state.get("human") or {})
    first_officer = human.get("officer_id", "")
    policy = state.get("policy") or {}

    validation_err: str | None = None
    for prompt_idx in range(MAX_HUMAN_PROMPTS):
        payload = {
            "stage": "second_review",
            "attempt": prompt_idx + 1,
            "application_id": state.get("application_id"),
            "first_officer_id": first_officer,
            "first_action": human.get("action"),
            "first_reason": human.get("reason"),
            "recommendation": policy.get("recommendation"),
            "rule_ids": policy.get("applicable_rule_ids") or [],
            "validation_error": validation_err,
        }
        response = interrupt(payload)
        if not isinstance(response, dict):
            validation_err = "Second review payload must be a dict with officer_id, action, reason."
            continue
        second_officer = str(
            response.get("second_officer_id") or response.get("officer_id") or ""
        ).strip()
        second_action = str(response.get("action") or human.get("action") or "").strip().lower()
        second_reason = str(response.get("reason", "")).strip()

        if not second_officer:
            validation_err = "second_officer_id is required."
            continue
        if second_officer == first_officer:
            validation_err = f"Second reviewer ({second_officer}) must differ from first officer ({first_officer})."
            continue
        if second_action not in VALID_HUMAN_ACTIONS:
            validation_err = f"Invalid second-review action {second_action!r}."
            continue
        if not second_reason:
            validation_err = "Written second-review reason is required."
            continue

        human["second_review"] = {
            "officer_id": second_officer,
            "action": second_action,
            "reason": second_reason,
            "decided_at": datetime.now(timezone.utc).isoformat(),
        }
        human["final_action"] = second_action
        return {
            "human": human,
            "trace": [
                {
                    "node": "second_review",
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "second_officer_id": second_officer,
                    "action": second_action,
                }
            ],
        }

    human["second_review"] = {
        "officer_id": "SYSTEM_ESCALATION",
        "action": "escalate",
        "reason": "Escalated after repeated invalid second-review payloads.",
        "decided_at": datetime.now(timezone.utc).isoformat(),
    }
    human["final_action"] = "escalate"
    return {
        "human": human,
        "errors": ["second_review_max_prompts_exceeded"],
        "trace": [{"node": "second_review", "duration_ms": round((time.monotonic() - t0) * 1000.0, 2), "action": "escalate"}],
    }


def finalize_node(state: dict[str, Any], deps: AgentRuntime) -> dict[str, Any]:
    """Node 8: Write append-only JSONL audit record (excluding any raw slip text)."""
    t0 = time.monotonic()
    app_id = str(state.get("application_id", "UNKNOWN"))
    policy = state.get("policy") or {}
    verification = state.get("verification") or {}
    score = state.get("score") or {}
    memo = state.get("memo") or {}
    human = state.get("human") or {}

    audit_entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "application_id": app_id,
        "application_date": state.get("application_date"),
        "rule_ids_applied": list(policy.get("applicable_rule_ids") or []),
        "flags": list(verification.get("flag_names") or []),
        "verified_net_salary": verification.get("verified_net_salary"),
        "calibrated_probability": score.get("calibrated_probability"),
        "risk_zone": score.get("zone"),
        "recommendation": policy.get("recommendation"),
        "requires_second_review": bool(policy.get("requires_second_review", False)),
        "memo_source": memo.get("source"),
        "human_decision": {
            "action": human.get("final_action") or human.get("action"),
            "first_action": human.get("action"),
            "reason": human.get("reason"),
            "officer_id": human.get("officer_id"),
            "decided_at": human.get("decided_at"),
            "second_review": human.get("second_review"),
        },
        "errors": list(state.get("errors") or []),
    }

    deps.audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = deps.audit_dir / f"{app_id}.jsonl"
    with open(audit_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")

    return {
        "audit_record": audit_entry,
        "trace": [{"node": "finalize", "duration_ms": round((time.monotonic() - t0) * 1000.0, 2), "audit_path": str(audit_path)}],
    }
