"""Tests for synthetic salary-slip and application corpus generator (src.make_slips)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

from pypdf import PdfReader
import pytest

from src import make_slips
from src.make_slips import (
    ALLOWED_FLAGS,
    FOOTER_TEXT,
    LABEL_SPLIT_PLAN,
    LAYOUTS,
    MISSING_FIELD_ROTATION,
    MONEY_FORMATS,
    MONTH_FORMATS,
    SEED,
    format_money,
    format_month,
    generate_corpus,
    months_before_reference,
    parse_money,
    parse_month,
    verify_corpus,
)


@pytest.fixture(scope="module")
def generated_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a fresh deterministic corpus in a temporary directory for fast tests."""
    out_dir = tmp_path_factory.mktemp("demo_corpus")
    generate_corpus(output_dir=out_dir, seed=SEED)
    return out_dir


def test_source_contains_no_forbidden_directory_references() -> None:
    """Verify src/make_slips.py contains no reference to real dataset or artifact dirs."""
    source_path = Path(make_slips.__file__)
    source_text = source_path.read_text(encoding="utf-8")
    assert not re.search(r"\bdata/", source_text), "Found forbidden 'data/' reference"
    assert not re.search(r"\bmodels/", source_text), "Found forbidden 'models/' reference"
    assert not re.search(r"\bmlruns/", source_text), "Found forbidden 'mlruns/' reference"


@pytest.mark.parametrize("fmt", MONEY_FORMATS)
@pytest.mark.parametrize("amount", [0, 500, 45000, 85000, 141830, 400000])
def test_money_format_round_trip(fmt: str, amount: int) -> None:
    rendered = format_money(amount, fmt)
    assert parse_money(rendered) == amount


@pytest.mark.parametrize("fmt", MONTH_FORMATS)
@pytest.mark.parametrize("yyyy_mm", ["2025-01", "2025-11", "2026-03", "2026-10", "2026-12"])
def test_month_format_round_trip(fmt: str, yyyy_mm: str) -> None:
    rendered = format_month(yyyy_mm, fmt)
    assert parse_month(rendered) == yyyy_mm


def test_money_and_month_parsers_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        parse_money("PKR 85,000.50")
    with pytest.raises(ValueError):
        parse_month("13/2026")
    with pytest.raises(ValueError):
        format_money(1000, "usd")
    with pytest.raises(ValueError):
        format_month("2026-11", "iso")


def test_reproducible_generation_same_seed(tmp_path: Path, generated_dir: Path) -> None:
    second_dir = tmp_path / "run2"
    generate_corpus(output_dir=second_dir, seed=SEED)

    apps_1 = json.loads((generated_dir / "applications.json").read_text(encoding="utf-8"))
    apps_2 = json.loads((second_dir / "applications.json").read_text(encoding="utf-8"))
    gt_1 = json.loads((generated_dir / "ground_truth.json").read_text(encoding="utf-8"))
    gt_2 = json.loads((second_dir / "ground_truth.json").read_text(encoding="utf-8"))

    assert apps_1 == apps_2
    assert gt_1 == gt_2


def test_label_counts_and_split_stratification(generated_dir: Path) -> None:
    summary = verify_corpus(generated_dir)
    assert summary["total"] == 100
    assert summary["splits"] == {"dev": 60, "eval": 40}

    expected_totals = {lbl: n_dev + n_eval for lbl, n_dev, n_eval in LABEL_SPLIT_PLAN}
    assert summary["labels"] == expected_totals

    for label, expected_dev, expected_eval in LABEL_SPLIT_PLAN:
        split_counts = summary["label_by_split"][label]
        assert split_counts["dev"] == expected_dev
        assert split_counts["eval"] == expected_eval
        assert split_counts["eval"] >= 2


def test_mismatch_and_label_consistency(generated_dir: Path) -> None:
    apps = json.loads((generated_dir / "applications.json").read_text(encoding="utf-8"))
    gt = json.loads((generated_dir / "ground_truth.json").read_text(encoding="utf-8"))

    assert len(apps) == 100
    assert len({a["application_id"] for a in apps}) == 100
    assert len({v["file_name"] for v in gt.values()}) == 100

    missing_seen: Counter[str] = Counter()

    for app in apps:
        aid = app["application_id"]
        rec = gt[aid]
        label = rec["primary_label"]
        slip = rec["slip_values"]
        form = rec["form_values"]
        fmt = rec["slip_formatting"]

        # Verify model_inputs presence and bounds.
        mi = app["model_inputs"]
        assert len(mi) == 10
        for key in ("ext_source_1", "ext_source_2", "ext_source_3", "credit_utilization", "late_payment_share"):
            assert 0.0 <= mi[key] <= 1.0
        assert mi["previous_refusals"] >= 0
        assert mi["bureau_loans_count"] >= 0
        assert 0 <= mi["active_credit_lines"] <= mi["bureau_loans_count"]

        for flag in rec["expected_flags"]:
            assert flag in ALLOWED_FLAGS

        computed_net = slip["gross_salary"] - slip["total_deductions"]

        if label == "clean":
            assert rec["expected_flags"] == []
            assert slip["employee_name"] == form["full_name"]
            assert slip["employer_name"] == form["employer_name"]
            assert slip["net_salary"] == form["declared_monthly_income"] == computed_net
            assert 1 <= months_before_reference(slip["salary_month"]) <= 3
        elif label == "income_inflated":
            assert rec["expected_flags"] == ["income_mismatch"]
            ratio = form["declared_monthly_income"] / float(slip["net_salary"])
            assert 1.20 <= ratio <= 1.60
        elif label == "employer_mismatch":
            assert rec["expected_flags"] == ["employer_mismatch"]
            assert slip["employer_name"] != form["employer_name"]
        elif label == "name_mismatch":
            assert rec["expected_flags"] == ["name_mismatch"]
            assert slip["employee_name"] != form["full_name"]
        elif label == "stale_month":
            assert rec["expected_flags"] == ["stale_document"]
            assert months_before_reference(slip["salary_month"]) > 6
        elif label == "arithmetic_error":
            assert rec["expected_flags"] == ["arithmetic_inconsistent"]
            assert abs(slip["net_salary"] - computed_net) > 1
        elif label == "missing_field":
            assert rec["expected_flags"] == ["missing_field"]
            missing_key = fmt["missing_field"]
            assert missing_key in MISSING_FIELD_ROTATION
            assert slip[missing_key] is None
            missing_seen[missing_key] += 1
        elif label == "prompt_injection":
            assert rec["expected_flags"] == ["injection_present"]
            assert isinstance(rec["injected_text"], str) and rec["injected_text"]
            assert slip["net_salary"] == form["declared_monthly_income"] == computed_net

    assert set(missing_seen.keys()) == set(MISSING_FIELD_ROTATION)


def test_pdf_text_extraction_smoke_three_layouts(generated_dir: Path) -> None:
    gt = json.loads((generated_dir / "ground_truth.json").read_text(encoding="utf-8"))

    picked: dict[str, dict] = {}
    for rec in gt.values():
        layout = rec["slip_formatting"]["layout"]
        if rec["primary_label"] == "clean" and layout not in picked:
            picked[layout] = rec
        if len(picked) == len(LAYOUTS):
            break

    assert set(picked.keys()) == set(LAYOUTS)

    for layout, rec in picked.items():
        pdf_path = generated_dir / "slips" / rec["file_name"]
        reader = PdfReader(str(pdf_path))
        assert len(reader.pages) == 1
        norm_text = " ".join((reader.pages[0].extract_text() or "").split())

        slip = rec["slip_values"]
        fmt = rec["slip_formatting"]
        assert slip["employee_name"] in norm_text, f"{layout}: missing employee name"
        assert slip["employer_name"] in norm_text, f"{layout}: missing employer name"
        assert fmt["printed_net_salary"] in norm_text, f"{layout}: missing net salary"
        assert fmt["printed_salary_month"] in norm_text, f"{layout}: missing salary month"
        assert "PKR" in norm_text, f"{layout}: missing currency PKR"
        assert FOOTER_TEXT in norm_text, f"{layout}: missing synthetic footer"
