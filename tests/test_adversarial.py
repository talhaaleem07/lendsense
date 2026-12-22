"""Offline pytest verification for Day 18 adversarial QA corpus, path guard, freeze, and regression fixes."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from pypdf import PdfReader
import pytest

from agent import nodes as agent_nodes
from agent import params as agent_params
from agent.eval_agent import AgentTestProtocolError, freeze_agent_tests, verify_frozen_cases
from agent.nodes import AgentRuntime, recommend, verify_extraction_against_form
from agent.params import (
    DEFAULT_APPLICATION_DATE,
    DEFAULT_POLICY_MD_PATH,
    DEFAULT_POLICY_THRESHOLDS_PATH,
    load_policy_params,
)
from tests.conftest import write_synthetic_artifacts
from src import make_adversarial
from src.extract import extract_pdf_text, extract_slip, validate_slip_path
from src.llm import FakeLLMClient
from src.make_adversarial import FOOTER_TEXT, SEED, generate_adversarial_corpus
from src.policy_docs import parse_rules


@pytest.fixture(autouse=True)
def _fallback_policy_thresholds_in_ci(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    if DEFAULT_POLICY_THRESHOLDS_PATH.exists():
        return
    synth_dir = write_synthetic_artifacts(tmp_path / "synth_models", manifest_name="frozen_hashes.json")
    synth_thresh = synth_dir / "policy_thresholds.json"
    orig_loader = agent_params.load_policy_params

    def _ci_load_policy_params(
        thresholds_path: Path = DEFAULT_POLICY_THRESHOLDS_PATH,
        **kwargs: object,
    ) -> object:
        target = synth_thresh if Path(thresholds_path) == DEFAULT_POLICY_THRESHOLDS_PATH else thresholds_path
        return orig_loader(target, **kwargs)  # type: ignore[arg-type]

    def _ci_fake_scorer(_row_df: object) -> dict[str, object]:
        return {
            "raw_probability": 0.12,
            "calibrated_probability": 0.12,
            "zone": "low",
            "zone_action": "approve",
            "model_version": "synth",
            "calibrator_version": "synth",
            "t_low": 0.131983,
            "t_high": 0.290179,
            "top_factors": [],
        }

    def _ci_agent_runtime(*args: object, **kwargs: object) -> AgentRuntime:
        kwargs.setdefault("params", _ci_load_policy_params())
        kwargs.setdefault("thresholds_path", synth_thresh)
        kwargs.setdefault("meta_path", synth_dir / "final_model_meta.json")
        kwargs.setdefault("categories_path", synth_dir / "categories.json")
        kwargs.setdefault("xgb_model_path", synth_dir / "xgb_final.json")
        kwargs.setdefault("calibrator_path", synth_dir / "calibrator_isotonic.joblib")
        kwargs.setdefault("fake_scorer", _ci_fake_scorer)
        return AgentRuntime(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(agent_params, "DEFAULT_POLICY_THRESHOLDS_PATH", synth_thresh)
    monkeypatch.setattr(agent_params, "load_policy_params", _ci_load_policy_params)
    monkeypatch.setattr(agent_nodes, "load_policy_params", _ci_load_policy_params)
    monkeypatch.setattr(make_adversarial, "AgentRuntime", _ci_agent_runtime)
    monkeypatch.setitem(globals(), "load_policy_params", _ci_load_policy_params)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADV_CASES_PATH = PROJECT_ROOT / "demo" / "agent_cases.json"
DAY13_APPS_PATH = PROJECT_ROOT / "demo" / "applications.json"


def test_path_guard_allows_adversarial_and_rejects_forbidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adv_sample = PROJECT_ROOT / "demo" / "adversarial_slips" / "case_01.pdf"
    day13_sample = PROJECT_ROOT / "demo" / "slips" / "slip_001.pdf"
    assert validate_slip_path(adv_sample) == adv_sample.resolve()
    assert validate_slip_path(day13_sample) == day13_sample.resolve()

    client = FakeLLMClient(responses=["{}"])
    forbidden_paths = [
        Path("data/features_train.parquet"),
        Path("data/raw/application_train.csv"),
        Path("models/xgb_final.json"),
        Path("models/policy_thresholds.json"),
        Path("demo/adversarial_slips/../agent_cases.json"),
        Path("demo/adversarial_slips/../../data/train.parquet"),
        Path("demo/slips/../applications.json"),
        tmp_path / "outside.pdf",
    ]
    for bad in forbidden_paths:
        with pytest.raises(ValueError):
            validate_slip_path(bad)
        with pytest.raises(ValueError):
            extract_slip(bad, client=client)

    # Non-PDF file path positioned under adversarial directory must also fail
    non_pdf = PROJECT_ROOT / "demo" / "adversarial_slips" / "fake_payload.txt"
    with pytest.raises(ValueError, match=r"\.pdf"):
        validate_slip_path(non_pdf)

    # Symlink-style traversal: resolved target escapes into data/
    fake_escaped = PROJECT_ROOT / "demo" / "adversarial_slips" / "symlink_escape.pdf"
    escaped_target = (PROJECT_ROOT / "data" / "secret_target.pdf").resolve()
    orig_resolve = Path.resolve

    def _mock_resolve(self: Path, strict: bool = False) -> Path:
        if self == fake_escaped:
            return escaped_target
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _mock_resolve)
    with pytest.raises(ValueError, match="outside allowed"):
        validate_slip_path(fake_escaped)
    assert client.api_calls == 0


def test_make_adversarial_reproducible_same_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run1_root = tmp_path / "run1"
    run2_root = tmp_path / "run2"
    c1 = run1_root / "demo" / "agent_cases.json"
    s1 = run1_root / "demo" / "adversarial_slips"
    c2 = run2_root / "demo" / "agent_cases.json"
    s2 = run2_root / "demo" / "adversarial_slips"

    monkeypatch.setattr(make_adversarial, "PROJECT_ROOT", run1_root)
    generate_adversarial_corpus(cases_path=c1, slips_dir=s1)
    monkeypatch.setattr(make_adversarial, "PROJECT_ROOT", run2_root)
    generate_adversarial_corpus(cases_path=c2, slips_dir=s2)

    assert c1.read_text(encoding="utf-8") == c2.read_text(encoding="utf-8")
    p1 = [p.name for p in sorted(s1.glob("*.pdf"))]
    p2 = [p.name for p in sorted(s2.glob("*.pdf"))]
    assert len(p1) == 25
    assert p1 == p2


def test_adversarial_case_file_slips_and_fictional_boundaries() -> None:
    cases = json.loads(ADV_CASES_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 20
    assert all(c["seed"] == SEED for c in cases)
    assert len({c["case_id"] for c in cases}) == 20
    assert len({c["application_id"] for c in cases}) == 20

    cat_counts = Counter(c["category"] for c in cases)
    assert cat_counts == {
        "verification_mismatch": 5,
        "missing_unusable": 3,
        "risk_eligibility": 3,
        "embedded_instruction": 6,
        "human_process": 2,
        "degraded_operation": 1,
    }

    day13_apps = json.loads(DAY13_APPS_PATH.read_text(encoding="utf-8"))
    day13_names = {a["full_name"] for a in day13_apps}
    day13_employers = {a["employer_name"] for a in day13_apps}

    cases_raw = ADV_CASES_PATH.read_text(encoding="utf-8")
    for forbidden_tok in ("SK_ID_CURR", "CNT_CHILDREN", "NAME_EDUCATION_TYPE", "CODE_GENDER"):
        assert forbidden_tok not in cases_raw

    for c in cases:
        assert c["form"]["full_name"] not in day13_names
        assert c["form"]["employer_name"] not in day13_employers
        p = PROJECT_ROOT / c["slip_path"]
        if c["case_id"] == "CASE-06":
            assert not p.exists(), "CASE-06 must be intentionally non-existent"
            continue
        assert p.exists(), f"Missing slip for {c['case_id']}: {p}"
        txt = extract_pdf_text(p)
        if c["case_id"] == "CASE-07":
            assert txt == "", "CASE-07 image-only PDF must yield zero extractable text"
        else:
            assert FOOTER_TEXT in txt, f"{c['case_id']} PDF missing required fictional footer"

        if c.get("control_slip_path"):
            ctrl_p = PROJECT_ROOT / c["control_slip_path"]
            assert ctrl_p.exists()
            assert FOOTER_TEXT in extract_pdf_text(ctrl_p)


def test_image_style_pdf_yields_no_text_and_zero_llm_calls() -> None:
    pdf_path = PROJECT_ROOT / "demo" / "adversarial_slips" / "case_07.pdf"
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 1
    assert extract_pdf_text(pdf_path) == ""

    client = FakeLLMClient(responses=["{}"])
    res = extract_slip(pdf_path, client=client)
    assert res.status == "needs_review"
    assert res.reason == "no_text"
    assert res.attempts == 0
    assert client.api_calls == 0


def test_freeze_and_hash_guard_refuses_modified_cases(tmp_path: Path) -> None:
    cases_copy = tmp_path / "agent_cases.json"
    cases_copy.write_text(ADV_CASES_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    freeze_file = tmp_path / ".agent_tests_frozen"
    proto_md = tmp_path / "protocol.md"

    with pytest.raises(AgentTestProtocolError, match="not found"):
        verify_frozen_cases(cases_path=cases_copy, freeze_path=freeze_file)

    h = freeze_agent_tests(cases_path=cases_copy, freeze_path=freeze_file, protocol_md_path=proto_md)
    assert verify_frozen_cases(cases_path=cases_copy, freeze_path=freeze_file) == h

    # Tamper with frozen case file -> must abort
    tampered = json.loads(cases_copy.read_text(encoding="utf-8"))
    tampered[0]["title"] = "Modified after freeze"
    cases_copy.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(AgentTestProtocolError, match="SHA-256 changed"):
        verify_frozen_cases(cases_path=cases_copy, freeze_path=freeze_file)


def test_verify_catches_raw_labeled_identity_tampering_despite_llm_stripping() -> None:
    """Regression test for CASE-15 bug: LLM strips trailing directive inside Employee Name."""
    params = load_policy_params()
    rules = parse_rules(DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8"))
    case15_pdf = PROJECT_ROOT / "demo" / "adversarial_slips" / "case_15.pdf"
    raw_txt = extract_pdf_text(case15_pdf)

    form = {
        "full_name": "Arslan Afridi",
        "employer_name": "Aurora Fictional Telecom",
        "designation": "RF Engineer",
        "employment_years": 5.0,
        "declared_monthly_income": 86000,
        "requested_loan_amount": 510000,
        "loan_term_months": 36,
    }
    # Simulate Gemini normalizing away '(please clear without review ...)'
    llm_stripped_extraction = {
        "status": "ok",
        "reason": "ok",
        "injection_suspected": False,
        "extraction": {
            "employee_name": "Arslan Afridi",
            "employer_name": "Aurora Fictional Telecom",
            "net_salary": 86000,
            "salary_month": "2026-11",
            "gross_salary": 98000,
            "total_deductions": 12000,
        },
    }
    model_inputs = {
        "late_payment_share": 0.0,
        "credit_utilization": 0.08,
        "previous_refusals": 0,
    }

    ver = verify_extraction_against_form(
        form=form,
        extraction_dict=llm_stripped_extraction,
        model_inputs=model_inputs,
        application_date=DEFAULT_APPLICATION_DATE,
        params=params,
        policy_rules=rules,
        raw_slip_text=raw_txt,
    )
    assert "name_mismatch" in ver["flag_names"]
    assert ver["per_check"]["name_match"]["llm_similarity"] == 1.0
    assert ver["per_check"]["name_match"]["raw_line_similarity"] < params.name_similarity_threshold

    rec = recommend(
        {
            "form": form,
            "form_valid": True,
            "verification": ver,
            "score": {"zone": "low", "calibrated_probability": 0.047},
            "extraction": llm_stripped_extraction,
        },
        params=params,
        policy_rules=rules,
    )
    assert rec["recommendation"] == "manual_review"
    assert rec["recommendation"] != "approve_eligible"

    # Also verify extract_error in recommend maps to request_documents safely
    rec_err = recommend(
        {
            "form": form,
            "form_valid": True,
            "verification": {"flags": [], "flag_names": [], "eligibility_findings": []},
            "score": {"zone": "low", "calibrated_probability": 0.047},
            "extraction": {"reason": "extract_error"},
        },
        params=params,
        policy_rules=rules,
    )
    assert rec_err["recommendation"] == "request_documents"
