"""Parser, validator, and ReportLab PDF exporter for the LendSense fictional policy."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import sys
from typing import Any

from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_MD_PATH = PROJECT_ROOT / "policy" / "lending_policy.md"
DEFAULT_POLICY_PDF_PATH = PROJECT_ROOT / "policy" / "lending_policy.pdf"
DEFAULT_THRESHOLDS_PATH = PROJECT_ROOT / "models" / "policy_thresholds.json"

REQUIRED_BANNER = (
    "Fictional policy for the LendSense portfolio demo. "
    "Not legal or financial advice; not based on any real institution's policy; "
    "not validated for real lending."
)

REQUIRED_SECTIONS: tuple[int, ...] = tuple(range(1, 12))
REQUIRED_FLAGS: tuple[str, ...] = (
    "income_mismatch",
    "employer_mismatch",
    "name_mismatch",
    "stale_document",
    "arithmetic_inconsistent",
    "missing_field",
    "injection_present",
)

MIN_RULE_WORDS = 8
MAX_RULE_WORDS = 120
MIN_PDF_PAGES = 5
MAX_PDF_PAGES = 8

_SECTION_RE = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")
_RULE_RE = re.compile(
    r"^\*\*([A-Za-z0-9_.\-]+)\s*\|\s*([^*]+?)\*\*\s*(?:—|--|-)\s*(.+?)\s*(?:\[tags:\s*([^\]]*)\])?\s*$"
)
_VERSION_RE = re.compile(r"Policy Version:\*{0,2}\s*`?([^`\s]+)`?", re.IGNORECASE)
_VALID_ID_RE = re.compile(r"^R-(\d+)\.(\d+)$")
_XREF_RE = re.compile(r"\bR-\d+\.\d+\b")


def compute_rule_hash(section_title: str, title: str, body: str) -> str:
    """Compute a stable SHA-256 content hash for a single parsed rule."""
    payload = "\n".join(
        [
            " ".join(section_title.strip().split()),
            " ".join(title.strip().split()),
            " ".join(body.strip().split()),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_rules(markdown_text: str) -> list[dict[str, Any]]:
    """Parse numbered sections and atomic rules from lending_policy.md text."""
    version_match = _VERSION_RE.search(markdown_text)
    policy_version = version_match.group(1).strip() if version_match else "unknown"

    rules: list[dict[str, Any]] = []
    current_sec_num: int | None = None
    current_sec_title = ""

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        sec_match = _SECTION_RE.match(line)
        if sec_match:
            current_sec_num = int(sec_match.group(1))
            current_sec_title = " ".join(sec_match.group(2).split())
            continue

        rule_match = _RULE_RE.match(line)
        if rule_match:
            rule_id = rule_match.group(1).strip()
            title = " ".join(rule_match.group(2).split())
            body = " ".join(rule_match.group(3).split())
            raw_tags = rule_match.group(4) or ""
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]

            sec_num = current_sec_num
            if sec_num is None:
                id_match = _VALID_ID_RE.match(rule_id)
                sec_num = int(id_match.group(1)) if id_match else 0

            rules.append(
                {
                    "rule_id": rule_id,
                    "section_number": sec_num,
                    "section_title": current_sec_title,
                    "title": title,
                    "body": body,
                    "tags": tags,
                    "policy_version": policy_version,
                    "content_hash": compute_rule_hash(current_sec_title, title, body),
                }
            )

    return rules


def run_validation_checks(
    rules: list[dict[str, Any]],
    thresholds_path: Path = DEFAULT_THRESHOLDS_PATH,
    *,
    policy_text: str | None = None,
    pdf_path: Path | None = None,
) -> list[tuple[str, bool, str]]:
    """Run individual policy integrity checks and return (name, passed, detail)."""
    checks: list[tuple[str, bool, str]] = []

    # 1. Non-empty & ID format/uniqueness
    id_problems: list[str] = []
    seen_ids: set[str] = set()
    by_section: dict[int, list[int]] = defaultdict(list)

    if not rules:
        id_problems.append("No rules were parsed from policy markdown.")

    for rule in rules:
        rid = rule["rule_id"]
        if rid in seen_ids:
            id_problems.append(f"Duplicate rule_id: {rid}")
        seen_ids.add(rid)

        m = _VALID_ID_RE.match(rid)
        if not m:
            id_problems.append(f"Malformed rule_id {rid!r} (expected R-<sec>.<n>)")
            continue
        id_sec, id_num = int(m.group(1)), int(m.group(2))
        if id_sec != rule["section_number"]:
            id_problems.append(
                f"Rule {rid} placed inside section {rule['section_number']}"
            )
        if id_num < 1:
            id_problems.append(f"Rule {rid} number must start at 1")
        by_section[rule["section_number"]].append(id_num)

    checks.append(
        (
            "Unique and well-formed rule IDs",
            not id_problems,
            "; ".join(id_problems) if id_problems else f"{len(rules)} unique IDs verified",
        )
    )

    # 2. All sections 1..11 exist & sequential numbering within each section
    present_secs = set(by_section.keys())
    missing_secs = [s for s in REQUIRED_SECTIONS if s not in present_secs]
    extra_secs = sorted(s for s in present_secs if s not in REQUIRED_SECTIONS)
    seq_problems: list[str] = []
    if missing_secs:
        seq_problems.append(f"Missing sections: {missing_secs}")
    if extra_secs:
        seq_problems.append(f"Unexpected sections outside 1-11: {extra_secs}")
    for sec in sorted(by_section):
        nums = sorted(by_section[sec])
        expected = list(range(1, len(nums) + 1))
        if nums != expected:
            seq_problems.append(
                f"Section {sec} numbering not sequential from 1: got {nums}, expected {expected}"
            )
    checks.append(
        (
            "Sections 1-11 present with sequential numbering",
            not seq_problems,
            "; ".join(seq_problems) if seq_problems else "Sections 1..11 sequential",
        )
    )

    # 3. Rule body word counts in [8, 120]
    length_problems: list[str] = []
    for rule in rules:
        wc = len(rule["body"].split())
        if wc < MIN_RULE_WORDS or wc > MAX_RULE_WORDS:
            length_problems.append(
                f"{rule['rule_id']} body has {wc} words (allowed {MIN_RULE_WORDS}-{MAX_RULE_WORDS})"
            )
    checks.append(
        (
            f"Rule body word counts ({MIN_RULE_WORDS}-{MAX_RULE_WORDS} words)",
            not length_problems,
            "; ".join(length_problems) if length_problems else "All rule bodies within range",
        )
    )

    # 4. Valid cross-references
    xref_problems: list[str] = []
    all_ids = {r["rule_id"] for r in rules}
    for rule in rules:
        for ref in _XREF_RE.findall(rule["body"]):
            if ref not in all_ids:
                xref_problems.append(f"{rule['rule_id']} cites nonexistent rule {ref}")
    checks.append(
        (
            "Valid rule cross-references",
            not xref_problems,
            "; ".join(xref_problems) if xref_problems else "All R-x.y references resolve",
        )
    )

    # 5. Threshold alignment against models/policy_thresholds.json
    thresh_problems: list[str] = []
    if not Path(thresholds_path).exists():
        thresh_problems.append(f"Thresholds file not found: {thresholds_path}")
    else:
        thresh = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
        t_low_pct = f"{float(thresh['t_low']) * 100.0:.1f}%"
        t_high_pct = f"{float(thresh['t_high']) * 100.0:.1f}%"
        sec5_text = " ".join(r["body"] for r in rules if r["section_number"] == 5)
        if t_low_pct not in sec5_text:
            thresh_problems.append(
                f"Section 5 missing expected approve boundary {t_low_pct} from {thresholds_path}"
            )
        if t_high_pct not in sec5_text:
            thresh_problems.append(
                f"Section 5 missing expected decline boundary {t_high_pct} from {thresholds_path}"
            )
    checks.append(
        (
            "Section 5 thresholds match policy_thresholds.json",
            not thresh_problems,
            "; ".join(thresh_problems) if thresh_problems else "13.2% and 29.0% verified",
        )
    )

    # 6. Required verification flag tag coverage
    all_tags = {tag for r in rules for tag in r["tags"]}
    missing_flags = [flag for flag in REQUIRED_FLAGS if flag not in all_tags]
    checks.append(
        (
            "All 7 verification flags tagged",
            not missing_flags,
            f"Missing flag tags: {missing_flags}" if missing_flags else "7/7 flags covered",
        )
    )

    # 7. Fictional-policy banner (when markdown text is supplied)
    if policy_text is not None:
        has_banner = REQUIRED_BANNER in " ".join(policy_text.split())
        checks.append(
            (
                "Fictional-policy disclaimer banner",
                has_banner,
                "Banner present" if has_banner else "Missing required fictional-policy banner",
            )
        )

    # 8. PDF page count & extractability (when pdf_path is supplied)
    if pdf_path is not None:
        pdf_problems: list[str] = []
        if not Path(pdf_path).exists():
            pdf_problems.append(f"Policy PDF missing: {pdf_path}")
        else:
            reader = PdfReader(str(pdf_path))
            num_pages = len(reader.pages)
            extracted = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
            if not (MIN_PDF_PAGES <= num_pages <= MAX_PDF_PAGES):
                pdf_problems.append(
                    f"PDF page count {num_pages} outside allowed {MIN_PDF_PAGES}-{MAX_PDF_PAGES}"
                )
            if len(extracted) < 500:
                pdf_problems.append("PDF extracted text unexpectedly short")
            if REQUIRED_BANNER not in " ".join(extracted.split()):
                pdf_problems.append("PDF text missing fictional-policy banner")
        checks.append(
            (
                f"Exported PDF ({MIN_PDF_PAGES}-{MAX_PDF_PAGES} pages, extractable)",
                not pdf_problems,
                "; ".join(pdf_problems) if pdf_problems else f"{len(PdfReader(str(pdf_path)).pages)} pages extracted cleanly",
            )
        )

    return checks


def validate_policy(
    rules: list[dict[str, Any]],
    thresholds_path: Path = DEFAULT_THRESHOLDS_PATH,
    *,
    policy_text: str | None = None,
    pdf_path: Path | None = None,
) -> list[str]:
    """Validate parsed policy rules and return list of failure descriptions (empty = pass)."""
    checks = run_validation_checks(
        rules,
        thresholds_path=thresholds_path,
        policy_text=policy_text,
        pdf_path=pdf_path,
    )
    return [f"{name}: {detail}" for name, passed, detail in checks if not passed]


def export_policy_pdf(
    md_path: Path = DEFAULT_POLICY_MD_PATH,
    pdf_path: Path = DEFAULT_POLICY_PDF_PATH,
) -> dict[str, Any]:
    """Export lending_policy.md to a clean, extractable 5-8 page A4 PDF using ReportLab."""
    md_text = md_path.read_text(encoding="utf-8")
    rules = parse_rules(md_text)
    if not rules:
        raise ValueError(f"No rules parsed from {md_path}")

    rl_config.invariant = 1
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title="LendSense Fictional Underwriting Policy v1.0",
        author="LendSense Portfolio Demo",
    )

    styles = getSampleStyleSheet()
    banner_style = ParagraphStyle(
        "PolicyBanner",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.0,
        leading=12.5,
        textColor=colors.HexColor("#7C2D12"),
        backColor=colors.HexColor("#FEF3C7"),
        borderColor=colors.HexColor("#F59E0B"),
        borderWidth=0.8,
        borderPadding=7,
        spaceAfter=10,
    )
    title_style = ParagraphStyle(
        "PolicyTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        alignment=0,
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "PolicyMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.0,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=8,
    )
    sec_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16.5,
        textColor=colors.HexColor("#1E3A5F"),
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    intro_style = ParagraphStyle(
        "SectionIntro",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#334155"),
        spaceAfter=6,
    )
    rule_style = ParagraphStyle(
        "RuleBlock",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.8,
        textColor=colors.HexColor("#111827"),
        spaceAfter=6.5,
    )

    story: list[Any] = []
    story.append(Paragraph(html.escape(REQUIRED_BANNER), banner_style))

    def _draw_page_chrome(canvas_obj: Any, _doc: Any) -> None:
        canvas_obj.saveState()
        canvas_obj.setFont("Helvetica", 7.5)
        canvas_obj.setFillColor(colors.HexColor("#64748B"))
        canvas_obj.drawString(
            20 * mm,
            11 * mm,
            "Fictional LendSense Demo Policy v1.0 — Not for Real Lending",
        )
        canvas_obj.drawRightString(A4[0] - 20 * mm, 11 * mm, f"Page {canvas_obj.getPageNumber()}")
        canvas_obj.restoreState()

    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line or line == REQUIRED_BANNER or line == "---":
            continue
        if line.startswith("# "):
            story.append(Paragraph(html.escape(line[2:].strip()), title_style))
            continue
        if line.startswith("- **"):
            cleaned = line[2:].replace("**", "").replace("`", "")
            story.append(Paragraph(html.escape(cleaned), meta_style))
            continue
        sec_match = _SECTION_RE.match(line)
        if sec_match:
            story.append(Spacer(1, 3))
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#CBD5E1")))
            story.append(
                Paragraph(
                    html.escape(f"{sec_match.group(1)}. {sec_match.group(2)}"),
                    sec_style,
                )
            )
            continue
        rule_match = _RULE_RE.match(line)
        if rule_match:
            rid = html.escape(rule_match.group(1).strip())
            rtitle = html.escape(" ".join(rule_match.group(2).split()))
            rbody = html.escape(" ".join(rule_match.group(3).split()))
            raw_tags = rule_match.group(4) or ""
            tag_str = html.escape(", ".join(t.strip() for t in raw_tags.split(",") if t.strip()))
            tag_html = f" <font color='#475569'><i>[tags: {tag_str}]</i></font>" if tag_str else ""
            story.append(
                Paragraph(
                    f"<b>{rid} | {rtitle}</b> — {rbody}{tag_html}",
                    rule_style,
                )
            )
            continue
        story.append(Paragraph(html.escape(line), intro_style))

    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)

    reader = PdfReader(str(pdf_path))
    pages = len(reader.pages)
    if not (MIN_PDF_PAGES <= pages <= MAX_PDF_PAGES):
        raise RuntimeError(
            f"Exported policy PDF has {pages} pages (expected {MIN_PDF_PAGES}-{MAX_PDF_PAGES})."
        )
    return {"pdf_path": str(pdf_path), "pages": pages, "rules": len(rules)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and export LendSense fictional lending policy.")
    parser.add_argument("--export-pdf", action="store_true", help="Export lending_policy.md to PDF.")
    parser.add_argument("--validate", action="store_true", help="Validate policy rules, thresholds, and PDF.")
    args = parser.parse_args(argv)

    if not args.export_pdf and not args.validate:
        parser.error("Provide --export-pdf and/or --validate.")

    if args.export_pdf:
        info = export_policy_pdf()
        print(f"Exported {info['pdf_path']} ({info['pages']} pages, {info['rules']} rules).")

    if args.validate:
        md_text = DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8")
        rules = parse_rules(md_text)
        checks = run_validation_checks(
            rules,
            thresholds_path=DEFAULT_THRESHOLDS_PATH,
            policy_text=md_text,
            pdf_path=DEFAULT_POLICY_PDF_PATH,
        )
        all_ok = True
        for name, passed, detail in checks:
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {name}: {detail}")
            if not passed:
                all_ok = False
        print(f"\nPolicy summary: {len(rules)} rules, {len(md_text.split())} words.")
        return 0 if all_ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
