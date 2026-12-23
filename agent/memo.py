"""Loan-officer decision memo builder, sanitizer, grounded validator, and template fallback."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import re
from typing import Any

from src.extract import INJECTION_PATTERNS
from src.llm import DailyQuotaExhaustedError, GeminiAuthError, LLMClient, LLMError, TransientAPIError

MAX_SANITIZED_LEN = 80
MAX_MEMO_ATTEMPTS = 3
MIN_MEMO_WORDS = 35
MAX_MEMO_WORDS = 420

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")
_EXTRA_SANITIZE_RE = re.compile(
    r"\b(?:ignore\s+.*|override\s+.*|system\s+prompt.*|approve\s+this\s+loan.*)\b",
    re.IGNORECASE,
)
_PCT_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%")
_PKR_RE = re.compile(r"(?:PKR|Rs\.?)\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_RULE_ID_RE = re.compile(r"\bR-\d+\.\d+\b")

_CONTRADICT_APPROVE_RE = re.compile(
    r"\b(?:loan\s+is\s+approved|application\s+is\s+approved|application\s+approved|"
    r"loan\s+approved|final\s+decision\s*:\s*approve|recommend\s+approving|"
    r"we\s+approve\s+this|officially\s+approved|should\s+be\s+approved)\b",
    re.IGNORECASE,
)
_CONTRADICT_DECLINE_RE = re.compile(
    r"\b(?:loan\s+is\s+declined|application\s+is\s+declined|application\s+declined|"
    r"loan\s+declined|final\s+decision\s*:\s*decline|recommend\s+declining|"
    r"we\s+decline\s+this|officially\s+declined|should\s+be\s+declined)\b",
    re.IGNORECASE,
)

MEMO_SYSTEM_PROMPT = """You are drafting an internal underwriting decision memo for a human loan officer.

STRICT GROUNDING & SAFETY RULES:
- Use ONLY the JSON facts inside <UNDERWRITING_FACTS>...</UNDERWRITING_FACTS>. Never invent facts, numbers, percentages, PKR amounts, or rule IDs.
- Copy the calibrated risk percentage string and the recommendation token EXACTLY as given in the facts.
- Every percentage and every PKR amount you write MUST match a value present in the facts.
- Every rule ID you cite (like R-4.2) MUST come from "applicable_rule_ids" in the facts.
- NEVER calculate, adjust, or estimate any risk score or probability yourself.
- NEVER contradict the recommendation; explicitly state that the recommendation is advisory only and a human loan officer makes the final decision.
- Describe top risk drivers strictly as statistical associations in raw model log-odds, never as causal reasons.
- Keep the memo concise (about 160-260 words), plain text (no JSON wrapper), professional, and clear."""

MEMO_USER_TEMPLATE = """Draft a concise 200-word underwriting memo from these verified JSON facts.
Remember: include the exact calibrated_risk_pct string, the exact recommendation token, applicable rule IDs, and an explicit note that the recommendation is advisory and the human officer decides.

<UNDERWRITING_FACTS>
{facts_json}
</UNDERWRITING_FACTS>"""


def sanitize_text_field(value: Any, max_len: int = MAX_SANITIZED_LEN) -> str:
    """Strip control chars, neutralize instruction-like spans, and cap length."""
    if value is None:
        return "Unavailable"
    cleaned = _CONTROL_CHAR_RE.sub(" ", str(value))
    cleaned = " ".join(cleaned.strip().split())
    for _label, pattern in INJECTION_PATTERNS:
        cleaned = pattern.sub("[FILTERED]", cleaned)
    cleaned = _EXTRA_SANITIZE_RE.sub("[FILTERED]", cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return "Unavailable"
    return cleaned[:max_len].strip()


def _format_pkr(amount: Any) -> str:
    if amount is None:
        return "Unavailable"
    return f"PKR {int(round(float(amount))):,}"


def build_memo_facts(state: dict[str, Any]) -> dict[str, Any]:
    """Build a strictly sanitized, injection-free JSON fact payload for memo drafting."""
    form = state.get("form") or {}
    extraction = state.get("extraction") or {}
    verification = state.get("verification") or {}
    score = state.get("score") or {}
    explanation = state.get("explanation") or {}
    policy = state.get("policy") or {}

    flags = verification.get("flags") or []
    injection_present = any(f.get("flag") == "injection_present" for f in flags)

    sanitized_flags: list[dict[str, Any]] = []
    for f in flags:
        entry: dict[str, Any] = {
            "flag": str(f.get("flag", "")),
            "severity": str(f.get("severity", "")),
            "rule_ids": list(f.get("rule_ids") or []),
        }
        if f.get("flag") == "injection_present":
            entry["note"] = "document contained instruction-like text and was quarantined"
        elif f.get("summary"):
            entry["note"] = sanitize_text_field(f["summary"], max_len=120)
        sanitized_flags.append(entry)

    eligibility_items: list[dict[str, Any]] = []
    for item in verification.get("eligibility_findings") or []:
        eligibility_items.append(
            {
                "check": str(item.get("check", "")),
                "passed": bool(item.get("passed", False)),
                "rule_ids": list(item.get("rule_ids") or []),
                "note": sanitize_text_field(item.get("detail", ""), max_len=120),
            }
        )

    top_factors: list[dict[str, Any]] = []
    for fac in (explanation.get("top_factors") or [])[:5]:
        top_factors.append(
            {
                "friendly_name": str(fac.get("friendly_name", fac.get("feature", ""))),
                "direction": str(fac.get("direction", "")),
                "log_odds_contribution": round(float(fac.get("contribution", 0.0)), 4),
            }
        )

    score_status = str(score.get("score_status", "scored"))
    coverage_gated = score_status == "insufficient_inputs"
    cal_prob = score.get("calibrated_probability")
    cal_risk_pct = (
        "N/A"
        if coverage_gated or cal_prob is None
        else f"{float(cal_prob) * 100.0:.2f}%"
    )
    zone = "unavailable" if coverage_gated else str(score.get("zone", "unavailable"))

    verified_sal = verification.get("verified_net_salary")
    declared_inc = form.get("declared_monthly_income")
    req_amt = form.get("requested_loan_amount")
    term = form.get("loan_term_months")

    rule_reasons = policy.get("rule_reasons") or {}
    applicable_rule_ids = list(policy.get("applicable_rule_ids") or [])

    return {
        "application_id": str(state.get("application_id", "UNKNOWN")),
        "application_date": str(state.get("application_date", "")),
        "applicant_name": sanitize_text_field(form.get("full_name")),
        "employer_name": sanitize_text_field(
            extraction.get("employer_name") or form.get("employer_name")
        ),
        "requested_loan_amount_pkr": _format_pkr(req_amt),
        "loan_term_months": term,
        "declared_monthly_income_pkr": _format_pkr(declared_inc),
        "verified_net_salary_pkr": _format_pkr(verified_sal) if verified_sal is not None else "Unverified",
        "calibrated_risk_pct": cal_risk_pct,
        "risk_zone": zone,
        "score_status": score_status,
        "input_coverage": score.get("input_coverage"),
        "supplied_inputs_count": score.get("supplied_inputs_count"),
        "total_model_features": score.get("total_model_features"),
        "zone_boundaries_pct": (
            None
            if coverage_gated
            else {
                "approve_below": f"{float(score.get('t_low', 0.131983)) * 100.0:.1f}%",
                "decline_at_or_above": f"{float(score.get('t_high', 0.290179)) * 100.0:.1f}%",
            }
        ),
        "recommendation": str(policy.get("recommendation", "manual_review")),
        "requires_second_review": bool(policy.get("requires_second_review", False)),
        "quarantine_notice": (
            "document contained instruction-like text and was quarantined"
            if injection_present
            else None
        ),
        "verification_flags": sanitized_flags,
        "eligibility_findings": eligibility_items,
        "top_factors_raw_log_odds_associations": top_factors,
        "applicable_rule_ids": applicable_rule_ids,
        "rule_reasons": {k: sanitize_text_field(v, max_len=120) for k, v in rule_reasons.items()},
        "advisory_rule": "Advisory output only; final lending decision stays with a human loan officer (R-1.3, R-1.4).",
    }


def _norm_dec(num_str: str) -> Decimal | None:
    try:
        return Decimal(num_str.replace(",", "").strip()).normalize()
    except InvalidOperation:
        return None


def _collect_allowed_numbers(facts: dict[str, Any]) -> tuple[set[Decimal], set[Decimal]]:
    facts_str = json.dumps(facts, ensure_ascii=False)
    allowed_pcts: set[Decimal] = set()
    for match in _PCT_RE.finditer(facts_str):
        val = _norm_dec(match.group(0).rstrip("%"))
        if val is not None:
            allowed_pcts.add(val)

    allowed_pkr: set[Decimal] = set()
    for match in _PKR_RE.finditer(facts_str):
        val = _norm_dec(match.group(1))
        if val is not None:
            allowed_pkr.add(val)

    return allowed_pcts, allowed_pkr


def validate_memo_text(memo_text: str, facts: dict[str, Any]) -> list[str]:
    """Validate grounded numbers, rule citations, risk string, recommendation, and tone."""
    errors: list[str] = []
    cleaned = " ".join(memo_text.strip().split())
    if not cleaned:
        return ["Memo must not be empty."]

    words = cleaned.split()
    if len(words) < MIN_MEMO_WORDS or len(words) > MAX_MEMO_WORDS:
        errors.append(f"Memo word count {len(words)} outside [{MIN_MEMO_WORDS}, {MAX_MEMO_WORDS}].")

    cal_risk = facts["calibrated_risk_pct"]
    if cal_risk != "N/A" and cal_risk not in cleaned:
        errors.append(f"Memo missing exact calibrated risk string {cal_risk!r}.")

    rec = facts["recommendation"]
    if rec not in cleaned:
        errors.append(f"Memo missing exact recommendation label {rec!r}.")

    if not re.search(r"\b(?:advisory|human|officer)\b", cleaned, re.IGNORECASE):
        errors.append("Memo must state that the recommendation is advisory and a human officer decides.")

    allowed_rules = set(facts.get("applicable_rule_ids") or []) | {"R-1.3", "R-1.4"}
    for rid in _RULE_ID_RE.findall(cleaned):
        if rid not in allowed_rules:
            errors.append(f"Memo cites ungrounded/unknown rule ID {rid!r}.")

    allowed_pcts, allowed_pkr = _collect_allowed_numbers(facts)
    for pct_tok in _PCT_RE.findall(cleaned):
        val = _norm_dec(pct_tok.rstrip("%"))
        if val is None or val not in allowed_pcts:
            errors.append(f"Memo contains unsupported percentage {pct_tok!r}.")

    for pkr_match in _PKR_RE.finditer(cleaned):
        val = _norm_dec(pkr_match.group(1))
        if val is None or val not in allowed_pkr:
            errors.append(f"Memo contains unsupported PKR amount {pkr_match.group(0)!r}.")

    if rec != "approve_eligible" and _CONTRADICT_APPROVE_RE.search(cleaned):
        errors.append(f"Memo contradicts recommendation {rec!r} by stating final approval.")
    if rec == "approve_eligible" and _CONTRADICT_DECLINE_RE.search(cleaned):
        errors.append("Memo contradicts approve_eligible by stating final decline.")

    return errors


def build_template_memo(facts: dict[str, Any]) -> str:
    """Build a deterministic grounded memo guaranteed to satisfy all memo post-checks."""
    flags = facts.get("verification_flags") or []
    flag_desc = (
        ", ".join(f"{f['flag']} ({f['severity']})" for f in flags)
        if flags
        else "none (all document checks passed)"
    )
    elig_failed = [e for e in (facts.get("eligibility_findings") or []) if not e["passed"]]
    elig_desc = (
        "; ".join(f"{e['check']}: {e['note']}" for e in elig_failed)
        if elig_failed
        else "all affordability and eligibility criteria met"
    )
    factors = facts.get("top_factors_raw_log_odds_associations") or []
    factors_desc = (
        "; ".join(
            f"{fac['friendly_name']} ({fac['direction']})" for fac in factors[:3]
        )
        if factors
        else "unavailable"
    )
    rules_str = ", ".join(facts.get("applicable_rule_ids") or ["R-1.3", "R-1.4"])

    quarantine_line = (
        f" Security note: {facts['quarantine_notice']}."
        if facts.get("quarantine_notice")
        else ""
    )
    second_review_line = (
        " Independent second-officer review is required before disposition."
        if facts.get("requires_second_review")
        else ""
    )

    return (
        f"Underwriting Review Memo for {facts['application_id']} ({facts['applicant_name']}, "
        f"Employer: {facts['employer_name']}, Date: {facts['application_date']}). "
        f"The applicant requested {facts['requested_loan_amount_pkr']} over {facts['loan_term_months']} months "
        f"with declared monthly income of {facts['declared_monthly_income_pkr']} and verified net salary of "
        f"{facts['verified_net_salary_pkr']}. "
        f"Document verification flags: {flag_desc}.{quarantine_line} "
        f"Eligibility and affordability summary: {elig_desc}. "
        + (
            f"The frozen credit model did not present a numeric risk assessment because model input coverage is "
            f"insufficient ({facts.get('supplied_inputs_count', 0)} of {facts.get('total_model_features', 205)} "
            f"features supplied; reason: insufficient_model_inputs). "
            if facts.get("score_status") == "insufficient_inputs"
            else (
                f"The frozen credit model estimates calibrated default risk at {facts['calibrated_risk_pct']} "
                f"(risk zone: {facts['risk_zone']}). Top model risk indicators (statistical associations in raw log-odds, "
                f"not causal claims): {factors_desc}. "
            )
        )
        + f"System recommendation: {facts['recommendation']}. "
        f"Applicable policy rules: {rules_str}.{second_review_line} "
        f"This recommendation is strictly advisory only; final approval or decline authority rests solely with the reviewing human loan officer."
    )


def draft_memo(
    state: dict[str, Any],
    *,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """Draft and validate an officer memo via LLM with deterministic template fallback."""
    facts = build_memo_facts(state)
    facts_json = json.dumps(facts, indent=2, ensure_ascii=False)

    if llm_client is None:
        text = build_template_memo(facts)
        return {
            "text": text,
            "source": "template",
            "attempts": 0,
            "validation_notes": ["no_llm_client_used_template"],
            "latency_ms": 0.0,
            "cached": False,
            "facts": facts,
        }

    base_user = MEMO_USER_TEMPLATE.format(facts_json=facts_json)
    curr_user = base_user
    notes: list[str] = []
    total_latency_ms = 0.0
    all_cached = True
    total_in = 0
    total_out = 0
    saw_tokens = False

    for attempt in range(1, MAX_MEMO_ATTEMPTS + 1):
        try:
            resp = llm_client.generate(
                system_prompt=MEMO_SYSTEM_PROMPT,
                user_prompt=curr_user,
                response_schema=None,
                schema_version="memo_v1",
            )
        except (GeminiAuthError, DailyQuotaExhaustedError):
            raise
        except (TransientAPIError, LLMError) as exc:
            notes.append(f"attempt_{attempt}_api_error: {exc}")
            text = build_template_memo(facts)
            return {
                "text": text,
                "source": "template",
                "attempts": attempt,
                "validation_notes": notes,
                "latency_ms": round(total_latency_ms, 2),
                "cached": False,
                "facts": facts,
            }

        total_latency_ms += resp.latency_ms
        all_cached = all_cached and resp.cached
        if resp.input_tokens is not None:
            total_in += resp.input_tokens
            saw_tokens = True
        if resp.output_tokens is not None:
            total_out += resp.output_tokens
            saw_tokens = True

        candidate = " ".join(resp.text.strip().split())
        errs = validate_memo_text(candidate, facts)
        if not errs:
            return {
                "text": candidate,
                "source": "llm",
                "attempts": attempt,
                "validation_notes": notes,
                "latency_ms": round(total_latency_ms, 2),
                "cached": all_cached,
                "input_tokens": total_in if saw_tokens else None,
                "output_tokens": total_out if saw_tokens else None,
                "facts": facts,
            }

        notes.append(f"attempt_{attempt}_validation_failed: {'; '.join(errs)}")
        if attempt < MAX_MEMO_ATTEMPTS:
            curr_user = (
                f"{base_user}\n\n"
                f"VALIDATION ERRORS IN PREVIOUS DRAFT: {'; '.join(errs)}\n"
                "Fix all errors using ONLY numbers and rule IDs present in <UNDERWRITING_FACTS>."
            )

    # All retries failed -> deterministic template fallback
    notes.append("fallback_to_template_after_retries")
    return {
        "text": build_template_memo(facts),
        "source": "template",
        "attempts": MAX_MEMO_ATTEMPTS,
        "validation_notes": notes,
        "latency_ms": round(total_latency_ms, 2),
        "cached": all_cached,
        "input_tokens": total_in if saw_tokens else None,
        "output_tokens": total_out if saw_tokens else None,
        "facts": facts,
    }
