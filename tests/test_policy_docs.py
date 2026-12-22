"""Tests for fictional lending policy parsing, validation, and pgvector store."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
import pytest

from src import policy_store
from src.policy_docs import (
    DEFAULT_POLICY_MD_PATH,
    DEFAULT_POLICY_PDF_PATH,
    DEFAULT_THRESHOLDS_PATH,
    REQUIRED_BANNER,
    REQUIRED_FLAGS,
    compute_rule_hash,
    parse_rules,
    validate_policy,
)
from src.policy_store import (
    DEFAULT_TABLE_NAME,
    DatabaseConfigError,
    DatabaseConnectionError,
    FakeEmbeddingClient,
    InMemoryPolicyStore,
    PostgresPolicyStore,
    ingest_policy_to_store,
    redact_db_secrets,
    search_rules,
)


def _make_minimal_valid_policy_md() -> str:
    """Create a self-contained synthetic 11-section policy passing all rule validators."""
    lines = [
        REQUIRED_BANNER,
        "",
        "# Synthetic Test Policy",
        "- **Policy Version:** `v1.0`",
        "",
    ]
    flag_cycle = list(REQUIRED_FLAGS)
    for sec in range(1, 12):
        lines.append(f"## {sec}. Section {sec} Title")
        if sec == 5:
            body = (
                "Applications below 13.2% risk are approve eligible while 29.0% or higher "
                "requires decline review per policy thresholds and rule R-1.1."
            )
            tags = "decision_zones, thresholds"
        elif sec == 4:
            body = (
                "Salary slips must include all required fields and pass freshness, name, "
                "employer, arithmetic, and security checks under rule R-1.1."
            )
            tags = ", ".join(flag_cycle)
        else:
            body = (
                f"This synthetic test rule defines clear requirements for section {sec} "
                "within the allowed eight to one hundred twenty word window."
            )
            tags = f"sec{sec}"
        lines.append(f"**R-{sec}.1 | Synthetic Rule {sec}** — {body} [tags: {tags}]")
        lines.append("")
    return "\n".join(lines)


def _write_temp_thresholds(tmp_path: Path, t_low: float = 0.131983, t_high: float = 0.290179) -> Path:
    p = tmp_path / "policy_thresholds.json"
    p.write_text(json.dumps({"t_low": t_low, "t_high": t_high}), encoding="utf-8")
    return p


def test_parse_rules_extracts_all_fields() -> None:
    md = _make_minimal_valid_policy_md()
    rules = parse_rules(md)
    assert len(rules) == 11
    sec4 = next(r for r in rules if r["rule_id"] == "R-4.1")
    assert sec4["section_number"] == 4
    assert sec4["section_title"] == "Section 4 Title"
    assert sec4["title"] == "Synthetic Rule 4"
    assert sec4["policy_version"] == "v1.0"
    assert set(REQUIRED_FLAGS).issubset(set(sec4["tags"]))
    assert len(sec4["content_hash"]) == 64


def test_content_hash_changes_when_body_changes() -> None:
    h1 = compute_rule_hash("Sec", "Title", "First version of rule body.")
    h2 = compute_rule_hash("Sec", "Title", "Second version of rule body.")
    h1_ws = compute_rule_hash("Sec", "Title", "First   version of\nrule body.")
    assert h1 == h1_ws
    assert h1 != h2


def test_validator_catches_all_error_classes(tmp_path: Path) -> None:
    good_thresh = _write_temp_thresholds(tmp_path)
    base_rules = parse_rules(_make_minimal_valid_policy_md())
    assert validate_policy(base_rules, good_thresh) == []

    # 1. Duplicate IDs
    dup_rules = [dict(r) for r in base_rules] + [dict(base_rules[0])]
    problems = validate_policy(dup_rules, good_thresh)
    assert any("Duplicate rule_id" in p for p in problems)

    # 2. Gap in numbering
    gap_rules = [dict(r) for r in base_rules]
    gap_rules.append(
        {
            **gap_rules[0],
            "rule_id": "R-1.3",
            "title": "Skipped 1.2",
            "content_hash": "abc",
        }
    )
    problems = validate_policy(gap_rules, good_thresh)
    assert any("not sequential" in p for p in problems)

    # 3. Broken cross-reference
    xref_rules = [dict(r) for r in base_rules]
    xref_rules[0] = {
        **xref_rules[0],
        "body": xref_rules[0]["body"] + " See nonexistent rule R-99.4 for details.",
    }
    problems = validate_policy(xref_rules, good_thresh)
    assert any("nonexistent rule R-99.4" in p for p in problems)

    # 4. Missing flag tag
    no_flag_rules = [dict(r) for r in base_rules]
    for i, r in enumerate(no_flag_rules):
        if "stale_document" in r["tags"]:
            no_flag_rules[i] = {
                **r,
                "tags": [t for t in r["tags"] if t != "stale_document"],
            }
    problems = validate_policy(no_flag_rules, good_thresh)
    assert any("stale_document" in p for p in problems)

    # 5. Over-long rule (> 120 words)
    long_rules = [dict(r) for r in base_rules]
    long_rules[0] = {
        **long_rules[0],
        "body": " ".join(["word"] * 125),
    }
    problems = validate_policy(long_rules, good_thresh)
    assert any("125 words" in p for p in problems)

    # 6. Threshold mismatch using temp thresholds JSON
    bad_thresh = _write_temp_thresholds(tmp_path, t_low=0.150, t_high=0.350)
    problems = validate_policy(base_rules, bad_thresh)
    assert any("15.0%" in p for p in problems)
    assert any("35.0%" in p for p in problems)


def test_real_lending_policy_passes_validation() -> None:
    if not DEFAULT_THRESHOLDS_PATH.exists():
        pytest.skip("models/policy_thresholds.json not present in CI")
    md_text = DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8")
    rules = parse_rules(md_text)
    problems = validate_policy(
        rules,
        thresholds_path=DEFAULT_THRESHOLDS_PATH,
        policy_text=md_text,
        pdf_path=DEFAULT_POLICY_PDF_PATH,
    )
    assert problems == []
    assert len(rules) >= 40


def test_amended_r42_contains_tags_version_and_both_numbers() -> None:
    md_text = DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8")
    assert "Change Log" in md_text
    assert "2026-12-17" in md_text
    rules = parse_rules(md_text)
    assert len(rules) == 56
    r42 = next(r for r in rules if r["rule_id"] == "R-4.2")
    assert r42["policy_version"] == "v1.1"
    assert {"verification", "stale_document"}.issubset(set(r42["tags"]))
    assert "3" in r42["body"]
    assert "6" in r42["body"]
    assert "2026-12-17" in r42["body"]
    assert len(r42["body"].split()) <= 120


def test_incremental_ingest_and_memory_search() -> None:
    rules = parse_rules(_make_minimal_valid_policy_md())
    store = InMemoryPolicyStore()
    embedder = FakeEmbeddingClient(output_dim=64)

    # Initial ingest embeds all 11 rules
    res1 = ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
    assert res1 == {"total_rules": 11, "unchanged": 0, "re_embedded": 11, "deleted": 0}
    calls_after_first = embedder.api_calls

    # Second ingest with unchanged rules re-embeds nothing
    res2 = ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
    assert res2 == {"total_rules": 11, "unchanged": 11, "re_embedded": 0, "deleted": 0}
    assert embedder.api_calls == calls_after_first

    # Modify 1 rule -> only 1 re-embedded
    edited_rules = [dict(r) for r in rules]
    edited_rules[3] = {
        **edited_rules[3],
        "body": edited_rules[3]["body"] + " Updated freshness and audit check.",
    }
    edited_rules[3]["content_hash"] = compute_rule_hash(
        edited_rules[3]["section_title"],
        edited_rules[3]["title"],
        edited_rules[3]["body"],
    )
    res3 = ingest_policy_to_store(store=store, rules=edited_rules, embedder=embedder)
    assert res3 == {"total_rules": 11, "unchanged": 10, "re_embedded": 1, "deleted": 0}

    # Remove 1 rule -> deleted from store
    shrunk_rules = edited_rules[:-1]
    res4 = ingest_policy_to_store(store=store, rules=shrunk_rules, embedder=embedder)
    assert res4 == {"total_rules": 10, "unchanged": 10, "re_embedded": 0, "deleted": 1}
    assert len(store.rows) == 10

    # Search with optional tag_filter
    hits = search_rules("freshness audit check", k=3, store=store, embedder=embedder)
    assert len(hits) == 3
    tagged_hits = search_rules(
        "freshness audit", k=3, tag_filter=["stale_document"], store=store, embedder=embedder
    )
    assert len(tagged_hits) == 1
    assert tagged_hits[0]["rule_id"] == "R-4.1"


def test_secrets_and_db_url_never_appear_in_output_or_exceptions(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_user = "secret_demo_user"
    fake_pass = "SuperSecretPass98765"
    fake_host = "ep-secret-pooler-999.us-east-2.aws.neon.tech"
    fake_url = f"postgresql://{fake_user}:{fake_pass}@{fake_host}/neondb?sslmode=require"
    fake_api_key = "AI" + "zaSecretFakeTestKey999888777"

    monkeypatch.setenv("DATABASE_URL", fake_url)
    monkeypatch.setenv("GEMINI_API_KEY", fake_api_key)

    def _fail_connect(*_args, **_kwargs):
        raise RuntimeError(f"Connection failed for {fake_url} with key {fake_api_key}")

    monkeypatch.setattr(policy_store.psycopg, "connect", _fail_connect)
    store = PostgresPolicyStore(table_name="temp_safe_test")

    with pytest.raises(DatabaseConnectionError) as exc_info:
        store.init_schema(embedding_dim=768)

    scrubbed = redact_db_secrets(
        f"Error connecting {fake_url} as {fake_user} with {fake_api_key}",
        db_url=fake_url,
        extra_secrets=[fake_api_key],
    )

    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(DatabaseConfigError) as cfg_exc:
        policy_store.load_database_url(env_path=None)

    captured = capsys.readouterr()
    combined = "\n".join(
        [str(exc_info.value), str(cfg_exc.value), scrubbed, captured.out, captured.err]
    )
    for secret_tok in (fake_url, fake_user, fake_pass, fake_host, fake_api_key):
        assert secret_tok not in combined


def _db_tests_enabled() -> bool:
    load_dotenv(Path(".env"), override=False)
    return os.getenv("RUN_DB_TESTS") == "1" and bool(os.getenv("DATABASE_URL", "").strip())


@pytest.mark.skipif(
    not _db_tests_enabled(),
    reason="Set RUN_DB_TESTS=1 and DATABASE_URL to run optional Neon pgvector integration test.",
)
def test_neon_pgvector_roundtrip_temp_table() -> None:
    temp_table = f"temp_policy_rules_test_{os.getpid()}"
    assert temp_table != DEFAULT_TABLE_NAME

    store = PostgresPolicyStore(table_name=temp_table)
    embedder = FakeEmbeddingClient(output_dim=768)
    rules = parse_rules(_make_minimal_valid_policy_md())

    try:
        store.init_schema(embedding_dim=768)
        summary = ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
        assert summary == {"total_rules": 11, "unchanged": 0, "re_embedded": 11, "deleted": 0}

        # Second ingest is idempotent
        summary2 = ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
        assert summary2["re_embedded"] == 0

        hits = search_rules(
            "freshness arithmetic verification",
            k=3,
            tag_filter=["stale_document"],
            store=store,
            embedder=embedder,
        )
        assert len(hits) == 1
        assert hits[0]["rule_id"] == "R-4.1"

        stats = store.get_stats()
        assert stats["row_count"] == 11
    finally:
        store.drop_table()
