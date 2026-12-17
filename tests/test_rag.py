"""Offline pytest suite for src.rag, src.eval_rag, and policy/eval_questions.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import pytest

from src import policy_store, rag
from src.eval_rag import (
    compute_retrieval_metrics_for_strategy,
    verify_protocol_hashes,
    wilson_ci,
)
from src.llm import FakeLLMClient, GeminiAuthError
from src.policy_docs import DEFAULT_POLICY_MD_PATH, parse_rules
from src.policy_store import (
    DatabaseConnectionError,
    FakeEmbeddingClient,
    InMemoryPolicyStore,
    ingest_policy_to_store,
)
from src.rag import (
    RAGLLMOutput,
    TfidfPolicyIndex,
    answer_policy_question,
    reciprocal_rank_fusion,
    validate_rag_answer,
)


def _setup_fake_memory_store() -> tuple[list[dict], InMemoryPolicyStore, FakeEmbeddingClient, TfidfPolicyIndex]:
    rules = parse_rules(DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8"))
    store = InMemoryPolicyStore()
    embedder = FakeEmbeddingClient(output_dim=64)
    ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
    tfidf_idx = TfidfPolicyIndex(rules)
    return rules, store, embedder, tfidf_idx


def test_rrf_fusion_order_and_deterministic_ties() -> None:
    dense = [("R-2.1", 0.9), ("R-1.1", 0.8), ("R-3.1", 0.7)]
    tfidf = [("R-1.1", 0.9), ("R-2.1", 0.8), ("R-4.1", 0.6)]
    fused = reciprocal_rank_fusion(dense, tfidf, k_rrf=60)

    # R-1.1 (ranks 2 & 1) and R-2.1 (ranks 1 & 2) have identical RRF scores;
    # deterministic tie-break sorts ascending by rule_id ("R-1.1" before "R-2.1").
    assert fused[0][0] == "R-1.1"
    assert fused[1][0] == "R-2.1"
    assert math.isclose(fused[0][1], 1.0 / 61 + 1.0 / 62, rel_tol=1e-9)
    assert math.isclose(fused[1][1], fused[0][1], rel_tol=1e-9)
    assert fused[2][0] == "R-3.1"
    assert fused[3][0] == "R-4.1"


def test_retrieval_metrics_hand_computed() -> None:
    rule_map = {
        "R-1.1": {"section_number": 1},
        "R-2.1": {"section_number": 2},
        "R-3.1": {"section_number": 3},
        "R-4.1": {"section_number": 4},
        "R-5.1": {"section_number": 5},
    }
    questions = [
        {"id": "Q1", "type": "paraphrase", "language": "en", "question": "q1", "gold_rule_ids": ["R-1.1"]},
        {"id": "Q2", "type": "multi_rule", "language": "en", "question": "q2", "gold_rule_ids": ["R-2.1", "R-3.1"]},
        {"id": "Q3", "type": "scenario", "language": "en", "question": "q3", "gold_rule_ids": ["R-4.1"]},
        {"id": "Q4", "type": "out_of_scope", "language": "en", "question": "q4", "gold_rule_ids": []},
    ]
    rankings = {
        # Hit at rank 1 (RR=1.0)
        "Q1": [("R-1.1", 0.9), ("R-2.1", 0.5), ("R-3.1", 0.4), ("R-4.1", 0.3), ("R-5.1", 0.2)],
        # First gold at rank 2 (RR=0.5), second gold at rank 5 -> all_gold@5 = True
        "Q2": [("R-5.1", 0.9), ("R-2.1", 0.8), ("R-1.1", 0.7), ("R-4.1", 0.6), ("R-3.1", 0.5)],
        # Gold at rank 4 -> hit@1=0, hit@3=0, hit@5=1, RR=0.25
        "Q3": [("R-1.1", 0.9), ("R-2.1", 0.8), ("R-3.1", 0.7), ("R-4.1", 0.6), ("R-5.1", 0.5)],
    }

    metrics = compute_retrieval_metrics_for_strategy(questions, rankings, rule_map)
    assert metrics["in_scope_count"] == 3
    assert metrics["out_of_scope_excluded_count"] == 1
    assert metrics["hit1_count"] == 1
    assert metrics["hit3_count"] == 2
    assert metrics["hit5_count"] == 3
    assert metrics["multi_rule_all_gold_at_5"] == 1.0
    assert math.isclose(metrics["mrr"], (1.0 + 0.5 + 0.25) / 3.0, abs_tol=1e-4)
    assert len(metrics["failures_top3"]) == 1
    assert metrics["failures_top3"][0]["id"] == "Q3"


def test_wilson_ci_known_values() -> None:
    low0, high0 = wilson_ci(0, 10)
    assert low0 == 0.0
    assert 0.25 <= high0 <= 0.35

    low_all, high_all = wilson_ci(10, 10)
    assert 0.65 <= low_all <= 0.75
    assert high_all == 1.0

    # For 25/30 (~83.33%), exact 95% Wilson CI is approx [0.6644, 0.9266]
    low25, high25 = wilson_ci(25, 30)
    assert math.isclose(low25, 0.6644, abs_tol=1e-3)
    assert math.isclose(high25, 0.9266, abs_tol=1e-3)


def test_tfidf_index_ranks_real_policy_r42_first_for_its_title() -> None:
    rules = parse_rules(DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8"))
    assert len(rules) == 56
    r42 = next(r for r in rules if r["rule_id"] == "R-4.2")
    idx = TfidfPolicyIndex(rules)
    ranked = idx.rank(r42["title"])
    assert len(ranked) == 56
    assert ranked[0][0] == "R-4.2"


def test_eval_questions_json_schema_coverage_and_low_jaccard() -> None:
    rules = parse_rules(DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8"))
    rule_map = {r["rule_id"]: r for r in rules}
    questions = json.loads(Path("policy/eval_questions.json").read_text(encoding="utf-8"))

    assert len(questions) == 30
    assert len({q["id"] for q in questions}) == 30

    expected_keys = {"id", "question", "language", "type", "gold_rule_ids", "note"}
    oos_count = 0
    roman_count = 0
    covered_sections: set[int] = set()

    def word_set(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", s.lower()))

    for q in questions:
        assert set(q.keys()) == expected_keys
        assert q["language"] in ("en", "roman_ur")
        if q["language"] == "roman_ur":
            roman_count += 1
        if q["type"] == "out_of_scope":
            assert q["gold_rule_ids"] == []
            oos_count += 1
        else:
            assert 1 <= len(q["gold_rule_ids"]) <= 3
            for rid in q["gold_rule_ids"]:
                assert rid in rule_map
                covered_sections.add(rule_map[rid]["section_number"])

        qw = word_set(q["question"])
        for rid, r in rule_map.items():
            rw = word_set(r["body"])
            jaccard = len(qw & rw) / len(qw | rw)
            assert jaccard < 0.50, f"Overlap too high ({jaccard:.3f}) between {q['id']} and {rid}"

    assert oos_count >= 3
    assert roman_count >= 4
    assert covered_sections == set(range(1, 12))


def test_answer_validator_citations_and_unsupported_numbers() -> None:
    rules = parse_rules(DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8"))
    rule_map = {r["rule_id"]: r for r in rules}
    retrieved = ["R-4.2", "R-3.2"]

    # 1. Reject citation not in retrieved set
    bad_cit = RAGLLMOutput(
        answer="Income below PKR 40,000 is declined [R-4.6].",
        can_answer=True,
        cited_rule_ids=["R-4.6"],
    )
    errs, _ = validate_rag_answer(bad_cit, retrieved_rule_ids=retrieved, rule_map=rule_map)
    assert any("not in the retrieved" in e for e in errs)

    # 2. Reject can_answer=True without citations
    no_cit = RAGLLMOutput(
        answer="Minimum salary is PKR 40,000.",
        can_answer=True,
        cited_rule_ids=[],
    )
    errs2, _ = validate_rag_answer(no_cit, retrieved_rule_ids=retrieved, rule_map=rule_map)
    assert any("at least one cited rule" in e for e in errs2)

    # 3. Flag unsupported number not present in cited rule
    unsup = RAGLLMOutput(
        answer="Minimum verified salary is PKR 55,000 [R-3.2].",
        can_answer=True,
        cited_rule_ids=["R-3.2"],
    )
    errs3, unsup_nums = validate_rag_answer(unsup, retrieved_rule_ids=retrieved, rule_map=rule_map)
    assert errs3 == []
    assert "55,000" in unsup_nums

    # 4. Accept fully grounded answer with exact numbers from cited rule
    good = RAGLLMOutput(
        answer="Applicants need at least PKR 40,000 verified net monthly salary [R-3.2].",
        can_answer=True,
        cited_rule_ids=["R-3.2"],
    )
    errs4, unsup4 = validate_rag_answer(good, retrieved_rule_ids=retrieved, rule_map=rule_map)
    assert errs4 == []
    assert unsup4 == []


def test_answer_retry_fallback_and_abstention() -> None:
    rules, store, embedder, tfidf_idx = _setup_fake_memory_store()

    # Always cites unretrieved/invalid rule -> retries 3 times then needs_review
    bad_client = FakeLLMClient(
        responses=[
            json.dumps(
                {"answer": "See [R-99.9].", "can_answer": True, "cited_rule_ids": ["R-99.9"]}
            )
        ]
    )
    res_fail = answer_policy_question(
        "What is the freshness window?",
        strategy="hybrid",
        k=5,
        llm_client=bad_client,
        store=store,
        embedder=embedder,
        rules=rules,
        tfidf_index=tfidf_idx,
    )
    assert res_fail.status == "needs_review"
    assert res_fail.attempts == 3
    assert bad_client.api_calls == 3
    assert "VALIDATION ERROR FROM PREVIOUS ATTEMPT" in bad_client.calls[1]["user_prompt"]

    # Abstention path returns status='no_answer' with empty citations
    abstain_client = FakeLLMClient(
        responses=[
            json.dumps(
                {
                    "answer": "The policy does not cover loan interest rates.",
                    "can_answer": False,
                    "cited_rule_ids": [],
                }
            )
        ]
    )
    res_oos = answer_policy_question(
        "What is the KIBOR interest rate?",
        strategy="hybrid",
        k=5,
        llm_client=abstain_client,
        store=store,
        embedder=embedder,
        rules=rules,
        tfidf_index=tfidf_idx,
    )
    assert res_oos.status == "no_answer"
    assert res_oos.can_answer is False
    assert res_oos.cited_rule_ids == []
    assert res_oos.attempts == 1


def test_protocol_hash_check_refuses_modified_questions(tmp_path: Path) -> None:
    real_q = json.loads(Path("policy/eval_questions.json").read_text(encoding="utf-8"))
    modified_q = tmp_path / "eval_questions.json"
    real_q[0]["question"] = "Tampered evaluation question text."
    modified_q.write_text(json.dumps(real_q), encoding="utf-8")

    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_protocol_hashes(
            questions_path=modified_q,
            protocol_path=Path("reports/rag_protocol.md"),
        )


def test_no_secrets_in_rag_errors_or_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_url = "postgresql://secret_rag_user:RagSecretPass99@ep-rag-hidden.neon.tech/neondb?sslmode=require"
    fake_key = "AI" + "zaFakeRagSecretKey123456789"
    monkeypatch.setenv("DATABASE_URL", fake_url)
    monkeypatch.setenv("GEMINI_API_KEY", fake_key)

    def _boom_connect(*_args, **_kwargs):
        raise RuntimeError(f"Failed connect {fake_url} using {fake_key}")

    monkeypatch.setattr(policy_store.psycopg, "connect", _boom_connect)
    store = policy_store.PostgresPolicyStore()
    with pytest.raises(DatabaseConnectionError) as db_exc:
        store.get_existing_hashes()

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(GeminiAuthError) as auth_exc:
        rag.GeminiClient(env_path=None)

    captured = capsys.readouterr()
    combined = "\n".join([str(db_exc.value), str(auth_exc.value), captured.out, captured.err])
    for tok in (fake_url, "secret_rag_user", "RagSecretPass99", "ep-rag-hidden.neon.tech", fake_key):
        assert tok not in combined
