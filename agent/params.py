"""Single source of truth for policy parameters, rule attributions, and score feature mapping."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_THRESHOLDS_PATH = PROJECT_ROOT / "models" / "policy_thresholds.json"
DEFAULT_POLICY_MD_PATH = PROJECT_ROOT / "policy" / "lending_policy.md"

DEFAULT_APPLICATION_DATE = "2026-12-17"


@dataclass(frozen=True)
class PolicyParams:
    """Numeric policy parameters and thresholds aligned with policy/lending_policy.md."""

    # Section 3: Eligibility and affordability
    min_employment_years: float = 1.0
    min_employment_months: int = 12
    min_verified_net_salary_pkr: int = 40_000
    min_loan_amount_pkr: int = 100_000
    max_loan_amount_pkr: int = 5_000_000
    permitted_loan_terms_months: tuple[int, ...] = (12, 24, 36, 48, 60)
    installment_buffer_multiplier: float = 1.10
    max_dbr_pct: float = 45.0
    bureau_late_share_review_threshold: float = 0.25
    bureau_utilization_review_threshold: float = 0.85
    bureau_refusals_review_threshold: int = 2

    # Section 4: Document verification & conservative R-4.2 interpretation
    slip_fresh_max_months: int = 3
    slip_stale_over_months: int = 6
    income_tolerance_pct: float = 10.0
    income_escalation_pct: float = 25.0
    arithmetic_tolerance_pkr: int = 1

    # Section 5: Calibrated risk decision zones (loaded from models/policy_thresholds.json)
    t_low: float = 0.1319832402234637
    t_high: float = 0.2901785714285714
    review_capacity: float = 0.15

    # Section 8 & 10: Oversight and exception limits
    four_eyes_decline_amount_pkr: int = 1_500_000
    exception_max_dbr_pct: float = 50.0

    # Code-level fuzzy matching thresholds (dev-tuned, not policy text numbers)
    name_similarity_threshold: float = 0.85
    employer_similarity_threshold: float = 0.85


# Attribution map linking each policy parameter to its governing rule ID and expected
# literal substring(s) in that rule's body text. Both 3 and 6 map to R-4.2.
PARAM_RULE_ATTRIBUTION: dict[str, tuple[str, tuple[str, ...]]] = {
    "min_employment_years": ("R-3.1", ("1.0",)),
    "min_employment_months": ("R-3.1", ("12",)),
    "min_verified_net_salary_pkr": ("R-3.2", ("40,000",)),
    "min_loan_amount_pkr": ("R-3.3", ("100,000",)),
    "max_loan_amount_pkr": ("R-3.3", ("5,000,000",)),
    "permitted_loan_terms_months": ("R-3.3", ("12", "24", "36", "48", "60")),
    "installment_buffer_multiplier": ("R-3.4", ("1.10",)),
    "max_dbr_pct": ("R-3.5", ("45.0%",)),
    "bureau_late_share_review_threshold": ("R-3.6", ("0.25",)),
    "bureau_utilization_review_threshold": ("R-3.6", ("0.85",)),
    "bureau_refusals_review_threshold": ("R-3.6", ("two",)),
    "slip_fresh_max_months": ("R-4.2", ("3",)),
    "slip_stale_over_months": ("R-4.2", ("6",)),
    "income_tolerance_pct": ("R-4.5", ("10.0%",)),
    "income_escalation_pct": ("R-4.6", ("25.0%",)),
    "arithmetic_tolerance_pkr": ("R-4.7", ("PKR 1",)),
    "t_low": ("R-5.1", ("13.2%",)),
    "t_high": ("R-5.3", ("29.0%",)),
    "review_capacity": ("R-5.5", ("15%",)),
    "four_eyes_decline_amount_pkr": ("R-8.3", ("1,500,000",)),
    "exception_max_dbr_pct": ("R-10.1", ("50.0%",)),
}


def load_policy_params(
    thresholds_path: Path = DEFAULT_POLICY_THRESHOLDS_PATH,
    *,
    name_similarity_threshold: float = 0.85,
    employer_similarity_threshold: float = 0.85,
) -> PolicyParams:
    """Load PolicyParams with calibrated zone boundaries from models/policy_thresholds.json."""
    payload = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    costs = payload.get("costs", {})
    return PolicyParams(
        t_low=float(payload["t_low"]),
        t_high=float(payload["t_high"]),
        review_capacity=float(costs.get("review_capacity", 0.15)),
        name_similarity_threshold=float(name_similarity_threshold),
        employer_similarity_threshold=float(employer_similarity_threshold),
    )


# Documented mapping from synthetic demo applicant inputs to the 205-feature model matrix.
# All unmapped Home Credit features remain NaN (handled natively by XGBoost hist splits).
DEMO_TO_MODEL_FEATURE_MAP: dict[str, dict[str, str]] = {
    "ext_source_1": {
        "target_feature": "EXT_SOURCE_1",
        "transform": "Direct float32 pass-through in [0, 1].",
    },
    "ext_source_2": {
        "target_feature": "EXT_SOURCE_2",
        "transform": "Direct float32 pass-through in [0, 1].",
    },
    "ext_source_3": {
        "target_feature": "EXT_SOURCE_3",
        "transform": "Direct float32 pass-through in [0, 1].",
    },
    "credit_utilization": {
        "target_feature": "CC_UTILIZATION_MEAN_12M",
        "transform": "Direct float32 mapping to 12-month credit card utilization.",
    },
    "late_payment_share": {
        "target_feature": "INS_LATE_SHARE_365D",
        "transform": "Direct float32 mapping to 365-day late installment share.",
    },
    "previous_refusals": {
        "target_feature": "PA_N_REFUSED",
        "transform": "Direct float32 mapping to count of refused prior applications.",
    },
    "bureau_loans_count": {
        "target_feature": "BU_BUREAU_LOANS",
        "transform": "Direct float32 mapping to total prior credit bureau loans.",
    },
    "active_credit_lines": {
        "target_feature": "BU_N_ACTIVE",
        "transform": "Direct float32 mapping to active bureau loans; also derives BU_ACTIVE_RATIO = active / bureau_loans_count.",
    },
    "requested_loan_amount": {
        "target_feature": "AMT_CREDIT",
        "transform": "Direct float32 mapping to AMT_CREDIT and AMT_GOODS_PRICE; feeds add_ratios() for CREDIT_INCOME and TERM.",
    },
    "verified_or_declared_monthly_income": {
        "target_feature": "AMT_INCOME_TOTAL",
        "transform": "Annualized (monthly_income * 12) using verified net salary when available, else declared monthly income; feeds add_ratios().",
    },
    "estimated_monthly_installment": {
        "target_feature": "AMT_ANNUITY",
        "transform": "Set to (requested_loan_amount / loan_term_months) * 1.10 (R-3.4) when term > 0; feeds add_ratios() for ANNUITY_INCOME and TERM.",
    },
    "employment_years": {
        "target_feature": "DAYS_EMPLOYED",
        "transform": "Converted to negative days (-employment_years * 365.25) with DAYS_EMPLOYED_ANOM = 0.0.",
    },
    "product_type": {
        "target_feature": "NAME_CONTRACT_TYPE",
        "transform": "Fixed to 'Cash loans' per R-1.2 personal installment loan scope.",
    },
}

UNMAPPED_DEMO_INPUTS: tuple[str, ...] = (
    "savings_buffer_months (no matching Home Credit feature; used as context only)",
    "debt_to_income_ratio (superseded by add_ratios CREDIT_INCOME / ANNUITY_INCOME and verified DBR in R-3.5)",
)


def compute_months_old(application_date: str, slip_month: str) -> int:
    """Compute whole calendar months between slip_month (YYYY-MM) and application_date (YYYY-MM-DD)."""
    app_parts = application_date.strip().split("-")
    slip_parts = slip_month.strip().split("-")
    if len(app_parts) < 2 or len(slip_parts) != 2:
        raise ValueError(f"Invalid dates: application_date={application_date!r}, slip_month={slip_month!r}")
    app_y, app_m = int(app_parts[0]), int(app_parts[1])
    slip_y, slip_m = int(slip_parts[0]), int(slip_parts[1])
    if not (1 <= app_m <= 12 and 1 <= slip_m <= 12):
        raise ValueError(f"Invalid month numbers: app={app_m}, slip={slip_m}")
    return (app_y * 12 + app_m) - (slip_y * 12 + slip_m)
