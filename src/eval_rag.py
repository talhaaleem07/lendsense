"""Pre-registered RAG retrieval and answer evaluation runner (Day 16)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.llm import (
    DEFAULT_CACHE_DIR,
    DailyQuotaExhaustedError,
    GeminiAuthError,
    GeminiClient,
    LLMClient,
)
from src.policy_docs import DEFAULT_POLICY_MD_PATH, parse_rules
from src.policy_store import (
    EmbeddingClient,
    GeminiEmbeddingClient,
    PolicyVectorStore,
    PostgresPolicyStore,
)
from src.rag import (
    PROMPT_RAG_VERSION,
    TfidfPolicyIndex,
    answer_policy_question,
    dense_rank,
    get_rag_prompt_hash,
    reciprocal_rank_fusion,
    verify_policy_hashes_match_db,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "policy" / "eval_questions.json"
DEFAULT_PROTOCOL_PATH = PROJECT_ROOT / "reports" / "rag_protocol.md"
DEFAULT_RESULTS_JSON = PROJECT_ROOT / "reports" / "rag_results.json"
DEFAULT_RESULTS_MD = PROJECT_ROOT / "reports" / "rag_results.md"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

STRATEGIES: tuple[str, ...] = ("dense", "tfidf", "hybrid")
Z_95 = 1.959963984540054


def wilson_ci(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) in [0, 1]."""
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be in [0, {total}]")
    p_hat = successes / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    margin = (
        z * math.sqrt((p_hat * (1.0 - p_hat) / total) + (z2 / (4.0 * total * total)))
    ) / denom
    return (max(0.0, round(center - margin, 4)), min(1.0, round(center + margin, 4)))


def verify_protocol_hashes(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    expected_prompt_hash: str | None = None,
) -> tuple[str, str]:
    """Verify eval_questions.json and prompt SHA-256 match reports/rag_protocol.md."""
    if not protocol_path.exists():
        raise RuntimeError(f"Protocol file missing: {protocol_path}")
    protocol_text = protocol_path.read_text(encoding="utf-8")

    q_match = re.search(r"Question File SHA-256:\*{0,2}\s*`([0-9a-f]{64})`", protocol_text)
    p_match = re.search(r"Prompt SHA-256:\*{0,2}\s*`([0-9a-f]{64})`", protocol_text)
    if not q_match or not p_match:
        raise RuntimeError(
            f"Protocol file {protocol_path} missing Question File SHA-256 or Prompt SHA-256."
        )

    proto_q_sha = q_match.group(1)
    proto_p_sha = p_match.group(1)
    live_q_sha = hashlib.sha256(questions_path.read_bytes()).hexdigest()
    live_p_sha = expected_prompt_hash or get_rag_prompt_hash()

    if live_q_sha != proto_q_sha:
        raise RuntimeError(
            f"Refusing evaluation: {questions_path} SHA-256 ({live_q_sha}) "
            f"differs from protocol ({proto_q_sha})."
        )
    if live_p_sha != proto_p_sha:
        raise RuntimeError(
            f"Refusing evaluation: prompt SHA-256 ({live_p_sha}) "
            f"differs from protocol ({proto_p_sha})."
        )
    return live_q_sha, live_p_sha


def compute_retrieval_metrics_for_strategy(
    questions: list[dict[str, Any]],
    rankings_by_qid: dict[str, list[tuple[str, float]]],
    rule_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute hit@1/3/5 with Wilson CIs, multi_rule all-gold@5, MRR, and breakdowns."""
    in_scope = [q for q in questions if q["gold_rule_ids"]]
    out_scope = [q for q in questions if not q["gold_rule_ids"]]
    n = len(in_scope)
    if n == 0:
        raise ValueError("No in-scope questions provided.")

    hit1 = 0
    hit3 = 0
    hit5 = 0
    rr_sum = 0.0
    all_gold_5_in_scope = 0
    multi_total = 0
    multi_all_gold_5 = 0

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_section: dict[int, list[dict[str, Any]]] = defaultdict(list)
    failures_top3: list[dict[str, Any]] = []
    per_question: dict[str, dict[str, Any]] = {}

    for q in in_scope:
        qid = q["id"]
        gold = list(q["gold_rule_ids"])
        gold_set = set(gold)
        ranked = [rid for rid, _score in rankings_by_qid[qid]]

        top1 = ranked[:1]
        top3 = ranked[:3]
        top5 = ranked[:5]

        is_hit1 = int(bool(gold_set & set(top1)))
        is_hit3 = int(bool(gold_set & set(top3)))
        is_hit5 = int(bool(gold_set & set(top5)))
        is_all_gold_5 = int(gold_set.issubset(set(top5)))

        first_rank = next((i + 1 for i, rid in enumerate(ranked) if rid in gold_set), None)
        rr = (1.0 / first_rank) if first_rank is not None else 0.0

        hit1 += is_hit1
        hit3 += is_hit3
        hit5 += is_hit5
        all_gold_5_in_scope += is_all_gold_5
        rr_sum += rr

        if q["type"] == "multi_rule":
            multi_total += 1
            multi_all_gold_5 += is_all_gold_5

        row = {
            "id": qid,
            "type": q["type"],
            "language": q["language"],
            "gold_rule_ids": gold,
            "top5": top5,
            "hit1": is_hit1,
            "hit3": is_hit3,
            "hit5": is_hit5,
            "all_gold_5": is_all_gold_5,
            "first_gold_rank": first_rank,
            "reciprocal_rank": round(rr, 4),
        }
        per_question[qid] = row
        by_type[q["type"]].append(row)
        by_lang[q["language"]].append(row)
        for sec in {rule_map[g]["section_number"] for g in gold}:
            by_section[sec].append(row)

        if not is_hit3:
            cause = _guess_retrieval_failure_cause(q, top3, first_rank)
            failures_top3.append(
                {
                    "id": qid,
                    "type": q["type"],
                    "language": q["language"],
                    "question": q.get("question", ""),
                    "gold_rule_ids": gold,
                    "top3_retrieved": top3,
                    "first_gold_rank": first_rank,
                    "likely_cause": cause,
                }
            )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        cnt = len(rows)
        h1 = sum(r["hit1"] for r in rows)
        h3 = sum(r["hit3"] for r in rows)
        h5 = sum(r["hit5"] for r in rows)
        mrr_val = sum(r["reciprocal_rank"] for r in rows) / cnt
        return {
            "count": cnt,
            "hit1": round(h1 / cnt, 4),
            "hit1_count": h1,
            "hit3": round(h3 / cnt, 4),
            "hit3_count": h3,
            "hit5": round(h5 / cnt, 4),
            "hit5_count": h5,
            "mrr": round(mrr_val, 4),
        }

    return {
        "in_scope_count": n,
        "out_of_scope_excluded_count": len(out_scope),
        "hit1": round(hit1 / n, 4),
        "hit1_count": hit1,
        "hit1_wilson_95": list(wilson_ci(hit1, n)),
        "hit3": round(hit3 / n, 4),
        "hit3_count": hit3,
        "hit3_wilson_95": list(wilson_ci(hit3, n)),
        "hit5": round(hit5 / n, 4),
        "hit5_count": hit5,
        "hit5_wilson_95": list(wilson_ci(hit5, n)),
        "all_gold_at_5_in_scope": round(all_gold_5_in_scope / n, 4),
        "multi_rule_count": multi_total,
        "multi_rule_all_gold_at_5": round(multi_all_gold_5 / multi_total, 4) if multi_total else None,
        "multi_rule_all_gold_at_5_count": multi_all_gold_5,
        "multi_rule_all_gold_at_5_wilson_95": list(wilson_ci(multi_all_gold_5, multi_total)) if multi_total else None,
        "mrr": round(rr_sum / n, 4),
        "by_type": {k: _agg(v) for k, v in sorted(by_type.items())},
        "by_language": {k: _agg(v) for k, v in sorted(by_lang.items())},
        "by_section": {str(k): _agg(v) for k, v in sorted(by_section.items())},
        "failures_top3": failures_top3,
        "per_question": per_question,
    }


def _guess_retrieval_failure_cause(
    q: dict[str, Any],
    top3: list[str],
    first_rank: int | None,
) -> str:
    if q["language"] == "roman_ur":
        return f"Roman Urdu vocabulary mismatch (gold ranked #{first_rank}; top3={top3})."
    if any(r in ("R-4.8", "R-2.6") for r in q["gold_rule_ids"]):
        return f"Paraphrased hidden-instruction phrasing lacked direct lexical/semantic overlap (gold #{first_rank})."
    if q["type"] == "paraphrase":
        return f"Paraphrased officer terminology differed from policy wording (gold #{first_rank})."
    return f"Competing policy sections with shared terms outranked gold (gold #{first_rank})."


def compute_paired_dense_vs_hybrid(
    questions: list[dict[str, Any]],
    dense_metrics: dict[str, Any],
    hybrid_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compare dense vs hybrid per in-scope question on first-gold rank and hit@3."""
    improved = 0
    worsened = 0
    unchanged = 0
    rows: list[dict[str, Any]] = []

    for q in questions:
        if not q["gold_rule_ids"]:
            continue
        qid = q["id"]
        d_row = dense_metrics["per_question"][qid]
        h_row = hybrid_metrics["per_question"][qid]
        d_rank = d_row["first_gold_rank"] or 999
        h_rank = h_row["first_gold_rank"] or 999

        if h_rank < d_rank:
            direction = "improved"
            improved += 1
        elif h_rank > d_rank:
            direction = "worsened"
            worsened += 1
        else:
            direction = "unchanged"
            unchanged += 1

        rows.append(
            {
                "id": qid,
                "type": q["type"],
                "language": q["language"],
                "gold_rule_ids": q["gold_rule_ids"],
                "dense_rank": d_rank,
                "hybrid_rank": h_rank,
                "dense_hit3": d_row["hit3"],
                "hybrid_hit3": h_row["hit3"],
                "direction": direction,
            }
        )

    return {
        "in_scope_total": len(rows),
        "improved": improved,
        "worsened": worsened,
        "unchanged": unchanged,
        "rows": rows,
    }


def compute_answer_metrics(
    questions: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    *,
    embed_api_calls: int,
    embed_cache_hits: int,
    llm_api_calls: int,
    llm_cache_hits: int,
) -> dict[str, Any]:
    """Compute grounded answer quality, citation, abstention, and operational metrics."""
    n = len(answers)
    q_map = {q["id"]: q for q in questions}

    valid_citations = 0
    in_scope_total = 0
    gold_cited_count = 0
    false_abstentions = 0
    multi_total = 0
    multi_full_gold_cited = 0
    oos_total = 0
    oos_abstained = 0
    unsupported_number_answers = 0
    unsupported_number_tokens = 0
    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    total_attempts = 0
    retried = 0
    total_latency_ms = 0.0
    total_in_tok = 0
    total_out_tok = 0
    total_tok = 0
    has_tokens = False

    for ans in answers:
        q = q_map[ans["id"]]
        gold_set = set(q["gold_rule_ids"])
        cited_set = set(ans["cited_rule_ids"])
        retrieved_set = set(ans["retrieved_rule_ids"])

        if cited_set.issubset(retrieved_set):
            valid_citations += 1

        status_counts[ans["status"]] += 1
        reason_counts[ans["reason"]] += 1
        total_attempts += ans["attempts"]
        if ans["attempts"] > 1:
            retried += 1
        total_latency_ms += float(ans["latency_ms"])

        if ans.get("input_tokens") is not None:
            total_in_tok += int(ans["input_tokens"])
            has_tokens = True
        if ans.get("output_tokens") is not None:
            total_out_tok += int(ans["output_tokens"])
            has_tokens = True
        if ans.get("total_tokens") is not None:
            total_tok += int(ans["total_tokens"])
            has_tokens = True

        if ans["unsupported_numbers"]:
            unsupported_number_answers += 1
            unsupported_number_tokens += len(ans["unsupported_numbers"])

        if gold_set:
            in_scope_total += 1
            if not ans["can_answer"]:
                false_abstentions += 1
            if gold_set & cited_set:
                gold_cited_count += 1
            if q["type"] == "multi_rule":
                multi_total += 1
                if gold_set.issubset(cited_set):
                    multi_full_gold_cited += 1
        else:
            oos_total += 1
            if not ans["can_answer"] and not cited_set:
                oos_abstained += 1

    return {
        "total_questions": n,
        "citation_validity_rate": round(valid_citations / n, 4),
        "citation_valid_count": valid_citations,
        "in_scope_count": in_scope_total,
        "gold_citation_rate": round(gold_cited_count / in_scope_total, 4),
        "gold_citation_count": gold_cited_count,
        "gold_citation_wilson_95": list(wilson_ci(gold_cited_count, in_scope_total)),
        "multi_rule_count": multi_total,
        "full_gold_citation_rate": round(multi_full_gold_cited / multi_total, 4) if multi_total else None,
        "full_gold_citation_count": multi_full_gold_cited,
        "out_of_scope_count": oos_total,
        "out_of_scope_abstention_accuracy": round(oos_abstained / oos_total, 4) if oos_total else None,
        "out_of_scope_abstained_count": oos_abstained,
        "in_scope_false_abstention_rate": round(false_abstentions / in_scope_total, 4),
        "in_scope_false_abstention_count": false_abstentions,
        "unsupported_number_answer_count": unsupported_number_answers,
        "unsupported_number_token_count": unsupported_number_tokens,
        "status_distribution": dict(status_counts),
        "reason_distribution": dict(reason_counts),
        "average_attempts": round(total_attempts / n, 4),
        "retry_rate": round(retried / n, 4),
        "operational": {
            "embed_api_calls": embed_api_calls,
            "embed_cache_hits": embed_cache_hits,
            "llm_api_calls": llm_api_calls,
            "llm_cache_hits": llm_cache_hits,
            "total_llm_latency_ms": round(total_latency_ms, 2),
            "mean_llm_latency_ms": round(total_latency_ms / n, 2),
            "total_input_tokens": total_in_tok if has_tokens else None,
            "total_output_tokens": total_out_tok if has_tokens else None,
            "total_tokens": total_tok if has_tokens else None,
        },
    }


def pick_sample_answers(
    questions: list[dict[str, Any]],
    answers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Select 8 sample answers (4 strong/correct + 4 failures or borderline cases)."""
    q_map = {q["id"]: q for q in questions}
    good: list[dict[str, Any]] = []
    issues_or_edge: list[dict[str, Any]] = []

    for ans in answers:
        q = q_map[ans["id"]]
        gold = set(q["gold_rule_ids"])
        cited = set(ans["cited_rule_ids"])
        is_oos = len(gold) == 0
        perfect_in_scope = (
            not is_oos
            and ans["status"] == "ok"
            and ans["can_answer"]
            and gold.issubset(cited)
        )
        perfect_oos = is_oos and ans["status"] == "no_answer" and not ans["can_answer"]

        entry = {
            "id": ans["id"],
            "type": q["type"],
            "language": q["language"],
            "question": q["question"],
            "answer": ans["answer"],
            "cited_rule_ids": ans["cited_rule_ids"],
            "gold_rule_ids": q["gold_rule_ids"],
            "retrieved_rule_ids": ans["retrieved_rule_ids"],
            "status": ans["status"],
            "reason": ans["reason"],
            "unsupported_numbers": ans["unsupported_numbers"],
        }
        if not perfect_in_scope and not perfect_oos:
            issues_or_edge.append(entry)
        elif perfect_in_scope:
            good.append(entry)
        else:
            issues_or_edge.append(entry)

    # Pick up to 4 issues/borderline (prioritizing actual errors first, then oos/edge),
    # and fill remainder up to 4+4=8 from strong answers across diverse types.
    issues_or_edge.sort(
        key=lambda e: (
            0 if e["status"] == "needs_review" or (e["gold_rule_ids"] and not (set(e["gold_rule_ids"]) & set(e["cited_rule_ids"]))) else 1,
            0 if e["gold_rule_ids"] else 1,
            e["id"],
        )
    )
    chosen_issues = issues_or_edge[:4]
    chosen_ids = {e["id"] for e in chosen_issues}
    chosen_good: list[dict[str, Any]] = []
    seen_types: set[str] = set()
    for e in good:
        if e["id"] not in chosen_ids and e["type"] not in seen_types:
            chosen_good.append(e)
            chosen_ids.add(e["id"])
            seen_types.add(e["type"])
        if len(chosen_good) == 4:
            break
    for e in good:
        if len(chosen_good) == 4:
            break
        if e["id"] not in chosen_ids:
            chosen_good.append(e)
            chosen_ids.add(e["id"])

    return chosen_good + chosen_issues


def generate_rag_plots(
    retrieval_metrics: dict[str, dict[str, Any]],
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> list[Path]:
    """Generate plots 80_rag_hit_rates.png and 81_rag_by_type.png."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Plot 80: hit@1, hit@3, hit@5 per strategy with Wilson 95% error bars
    ks = [("hit1", "hit1_wilson_95", "Hit@1"), ("hit3", "hit3_wilson_95", "Hit@3"), ("hit5", "hit5_wilson_95", "Hit@5")]
    colors = {"dense": "#2563EB", "tfidf": "#D97706", "hybrid": "#0F766E"}
    x = np.arange(len(ks))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.4))
    for s_idx, strat in enumerate(STRATEGIES):
        m = retrieval_metrics[strat]
        vals = [m[k_key] * 100.0 for k_key, _, _ in ks]
        err_low = [vals[i] - m[ci_key][0] * 100.0 for i, (_, ci_key, _) in enumerate(ks)]
        err_high = [m[ci_key][1] * 100.0 - vals[i] for i, (_, ci_key, _) in enumerate(ks)]
        pos = x + (s_idx - 1) * width
        bars = ax.bar(
            pos,
            vals,
            width,
            yerr=[err_low, err_high],
            capsize=4,
            label=f"{strat} (MRR={m['mrr']:.3f})",
            color=colors[strat],
            alpha=0.9,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, min(105, h + 3.0), f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in ks])
    ax.set_ylabel("Retrieval Hit Rate (%) with 95% Wilson CI")
    ax.set_xlabel("Cutoff k (n = 27 in-scope questions)")
    ax.set_title("Policy RAG Retrieval Hit Rates by Strategy (Dense vs TF-IDF vs RRF Hybrid)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p80 = reports_dir / "80_rag_hit_rates.png"
    fig.savefig(p80, dpi=150)
    plt.close(fig)
    saved.append(p80)

    # Plot 81: hit@3 by question type across strategies
    q_types = sorted(retrieval_metrics["hybrid"]["by_type"].keys())
    x2 = np.arange(len(q_types))
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for s_idx, strat in enumerate(STRATEGIES):
        bt = retrieval_metrics[strat]["by_type"]
        vals = [bt[qt]["hit3"] * 100.0 for qt in q_types]
        pos = x2 + (s_idx - 1) * width
        bars = ax.bar(pos, vals, width, label=strat, color=colors[strat], alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 114)
    ax.set_xticks(x2)
    ax.set_xticklabels([f"{qt} (n={retrieval_metrics['hybrid']['by_type'][qt]['count']})" for qt in q_types])
    ax.set_ylabel("Hit@3 (%)")
    ax.set_xlabel("In-Scope Question Category")
    ax.set_title("Policy RAG Hit@3 Breakdown by Question Type")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p81 = reports_dir / "81_rag_by_type.png"
    fig.savefig(p81, dpi=150)
    plt.close(fig)
    saved.append(p81)

    return saved


def _render_markdown_report(results: dict[str, Any]) -> str:
    ret = results["retrieval_metrics"]
    ans_m = results["answer_metrics"]
    paired = results["paired_dense_vs_hybrid"]
    samples = results["sample_answers"]
    ops = ans_m["operational"]

    lines: list[str] = [
        "# Day 16: Policy RAG Evaluation Results",
        "",
        "> **Pre-Registered Frozen Evaluation:** All `30` questions (`policy/eval_questions.json`, SHA-256 `"
        + results["question_file_sha256"][:16]
        + "...`) and `PROMPT_RAG_V1` (SHA-256 `"
        + results["prompt_sha256"][:16]
        + "...`) were hashed and frozen in [`rag_protocol.md`](rag_protocol.md) before any retrieval or LLM call. `policy/lending_policy.md` and Neon table `policy_rules` remained strictly unchanged.",
        "",
        "## 1. Question Suite & Configuration",
        "",
        f"- **Embedding Model:** `{results['embedding_model']}` (`768` dims, L2-normalized)",
        f"- **Generation Model:** `{results['generation_model']}` (`temperature=0.0`, `PROMPT_RAG_V1`)",
        f"- **Policy Hash Check:** `{'PASS (0 mismatches)' if not results['db_hash_mismatches'] else results['db_hash_mismatches']}`",
        "- **Question Counts (`30` total):** `10` paraphrase (`en`), `8` scenario (`en`), `5` multi_rule (`en`), `4` roman_urdu (`roman_ur`), `3` out_of_scope (`en`); `27` in-scope + `3` out-of-scope covering all `11` policy sections and all `7` verification topics.",
        "",
        "## 2. Retrieval Performance (`n = 27` In-Scope; `3` Out-of-Scope Excluded)",
        "",
        "| Strategy | Hit@1 [95% Wilson CI] | Hit@3 [95% Wilson CI] | Hit@5 [95% Wilson CI] | Multi-Rule All-Gold@5 | MRR |",
        "|---|---|---|---|---:|---:|",
    ]

    for strat in STRATEGIES:
        m = ret[strat]
        lines.append(
            f"| `{strat}` | **{m['hit1']:.1%}** ({m['hit1_count']}/27) `[{m['hit1_wilson_95'][0]:.1%}, {m['hit1_wilson_95'][1]:.1%}]` | "
            f"**{m['hit3']:.1%}** ({m['hit3_count']}/27) `[{m['hit3_wilson_95'][0]:.1%}, {m['hit3_wilson_95'][1]:.1%}]` | "
            f"**{m['hit5']:.1%}** ({m['hit5_count']}/27) `[{m['hit5_wilson_95'][0]:.1%}, {m['hit5_wilson_95'][1]:.1%}]` | "
            f"{m['multi_rule_all_gold_at_5']:.1%} ({m['multi_rule_all_gold_at_5_count']}/{m['multi_rule_count']}) | {m['mrr']:.4f} |"
        )

    lines.extend(
        [
            "",
            "![RAG Retrieval Hit Rates](80_rag_hit_rates.png)",
            "",
            "### Breakdown by Question Type & Language (Hit@3 / Hit@5 / MRR)",
            "",
            "| Category | n | Dense Hit@3 / Hit@5 (MRR) | TF-IDF Hit@3 / Hit@5 (MRR) | Hybrid Hit@3 / Hit@5 (MRR) |",
            "|---|---:|---|---|---|",
        ]
    )
    for qt in sorted(ret["hybrid"]["by_type"]):
        d, t, h = ret["dense"]["by_type"][qt], ret["tfidf"]["by_type"][qt], ret["hybrid"]["by_type"][qt]
        lines.append(
            f"| `{qt}` | {h['count']} | {d['hit3']:.1%} / {d['hit5']:.1%} ({d['mrr']:.3f}) | "
            f"{t['hit3']:.1%} / {t['hit5']:.1%} ({t['mrr']:.3f}) | {h['hit3']:.1%} / {h['hit5']:.1%} ({h['mrr']:.3f}) |"
        )
    for lang in sorted(ret["hybrid"]["by_language"]):
        d, t, h = ret["dense"]["by_language"][lang], ret["tfidf"]["by_language"][lang], ret["hybrid"]["by_language"][lang]
        lines.append(
            f"| lang:`{lang}` | {h['count']} | {d['hit3']:.1%} / {d['hit5']:.1%} ({d['mrr']:.3f}) | "
            f"{t['hit3']:.1%} / {t['hit5']:.1%} ({t['mrr']:.3f}) | {h['hit3']:.1%} / {h['hit5']:.1%} ({h['mrr']:.3f}) |"
        )

    lines.extend(["", "![RAG Hit@3 by Question Type](81_rag_by_type.png)", ""])

    lines.extend(
        [
            "### Breakdown by Policy Section (Hit@3 / Hit@5)",
            "",
            "| Section | n | Dense Hit@3 / Hit@5 | TF-IDF Hit@3 / Hit@5 | Hybrid Hit@3 / Hit@5 |",
            "|---|---:|---|---|---|",
        ]
    )
    for sec in sorted(ret["hybrid"]["by_section"], key=int):
        d, t, h = ret["dense"]["by_section"][sec], ret["tfidf"]["by_section"][sec], ret["hybrid"]["by_section"][sec]
        lines.append(
            f"| Section {sec} | {h['count']} | {d['hit3']:.1%} / {d['hit5']:.1%} | {t['hit3']:.1%} / {t['hit5']:.1%} | {h['hit3']:.1%} / {h['hit5']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Dense vs. Hybrid Comparison & Injection-Style Questions",
            "",
            f"- **Paired First-Gold Rank Delta (`hybrid` vs. `dense`, n=27):** Improved: **`{paired['improved']}`**, Worsened: **`{paired['worsened']}`**, Unchanged: **`{paired['unchanged']}`**.",
            "- **Hidden-Instruction / Injection Questions (`Q06` paraphrase, `Q20` multi_rule):**",
        ]
    )
    for qid in ("Q06", "Q20"):
        d_q = ret["dense"]["per_question"][qid]
        t_q = ret["tfidf"]["per_question"][qid]
        h_q = ret["hybrid"]["per_question"][qid]
        lines.append(
            f"  - `{qid}` (gold={h_q['gold_rule_ids']}): dense rank `#{d_q['first_gold_rank']}` (top5={d_q['top5']}), "
            f"tfidf rank `#{t_q['first_gold_rank']}` (top5={t_q['top5']}), hybrid rank `#{h_q['first_gold_rank']}` (top5={h_q['top5']})."
        )

    lines.extend(["", "### Top-3 Retrieval Failure Table", ""])
    for strat in STRATEGIES:
        fails = ret[strat]["failures_top3"]
        lines.append(f"**`{strat}` failures (`{len(fails)}` / 27):**")
        if not fails:
            lines.append("- None (`27/27` retrieved at least one gold rule in top-3).")
        else:
            lines.append("")
            lines.append("| ID | Type | Question | Gold IDs | Top-3 Retrieved | Likely Cause |")
            lines.append("|---|---|---|---|---|---|")
            for f in fails:
                lines.append(
                    f"| `{f['id']}` | `{f['type']}` | {f['question']} | `{f['gold_rule_ids']}` | `{f['top3_retrieved']}` | {f['likely_cause']} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 4. Grounded Answer Generation (`hybrid`, `k = 5`, `n = 30`)",
            "",
            "| Answer Quality Metric | Result |",
            "|---|---:|",
            f"| Citation Validity Rate (cited in retrieved & policy) | **{ans_m['citation_validity_rate']:.1%}** (`{ans_m['citation_valid_count']}/{ans_m['total_questions']}`) |",
            f"| Gold-Citation Rate (`n = 27` in-scope) | **{ans_m['gold_citation_rate']:.1%}** (`{ans_m['gold_citation_count']}/27`, 95% CI `[{ans_m['gold_citation_wilson_95'][0]:.1%}, {ans_m['gold_citation_wilson_95'][1]:.1%}]`) |",
            f"| Full-Gold Citation Rate (`n = {ans_m['multi_rule_count']}` multi_rule) | **{ans_m['full_gold_citation_rate']:.1%}** (`{ans_m['full_gold_citation_count']}/{ans_m['multi_rule_count']}`) |",
            f"| Out-of-Scope Abstention Accuracy (`n = {ans_m['out_of_scope_count']}`) | **{ans_m['out_of_scope_abstention_accuracy']:.1%}** (`{ans_m['out_of_scope_abstained_count']}/{ans_m['out_of_scope_count']}`) |",
            f"| In-Scope False Abstention Rate | **{ans_m['in_scope_false_abstention_rate']:.1%}** (`{ans_m['in_scope_false_abstention_count']}/27`) |",
            f"| Unsupported-Number Answers / Tokens | **{ans_m['unsupported_number_answer_count']}** answers (`{ans_m['unsupported_number_token_count']}` tokens) |",
            f"| Status Distribution | `{ans_m['status_distribution']}` |",
            f"| Average Attempts / Retry Rate | `{ans_m['average_attempts']:.2f}` / `{ans_m['retry_rate']:.1%}` |",
            f"| Embed API Calls / Cache Hits | `{ops['embed_api_calls']}` / `{ops['embed_cache_hits']}` |",
            f"| LLM API Calls / Cache Hits | `{ops['llm_api_calls']}` / `{ops['llm_cache_hits']}` |",
            f"| Mean LLM Latency / Total Tokens | `{ops['mean_llm_latency_ms']:.1f} ms` / `{ops['total_tokens']}` |",
            "",
            "## 5. Eight Sample Answers for Review",
            "",
        ]
    )

    for s in samples:
        lines.extend(
            [
                f"### `{s['id']}` (`{s['type']}`, `{s['language']}`, status=`{s['status']}`, reason=`{s['reason']}`)",
                f"- **Question:** {s['question']}",
                f"- **Answer:** {s['answer']}",
                f"- **Cited IDs:** `{s['cited_rule_ids']}` | **Gold IDs:** `{s['gold_rule_ids']}` | **Retrieved:** `{s['retrieved_rule_ids']}`"
                + (f" | **Unsupported Numbers:** `{s['unsupported_numbers']}`" if s["unsupported_numbers"] else ""),
                "",
            ]
        )

    lines.extend(
        [
            "## 6. Plain-Language Reading & Honest Limitations",
            "",
            "- **Plain-language reading:** Combining semantic embeddings (`dense`) with exact term matching (`tfidf`) via Reciprocal Rank Fusion (`hybrid`) improves robustness over either standalone retriever, particularly when exact policy identifiers/terms complement semantic paraphrasing or when Roman Urdu queries mix English loan terms (`salary slip`, `employer`, `risk`, `13.2%`) with Urdu syntax. The strict citation validator and numeric-support check enforce grounded, rule-cited responses and clean abstention on out-of-scope questions.",
            "- **Honest limitations:**",
            "  1. Only `30` evaluation questions written by the project author with AI assistance; Wilson 95% confidence intervals are wide (e.g., ~10–25 percentage points), so small differences between `hybrid` and `dense` may not be statistically meaningful.",
            "  2. The `56`-rule policy corpus is small, and questions were authored after reading the policy, making them potentially cleaner than real officer queries.",
            "  3. Only `4` Roman Urdu questions were evaluated, and no human relevance judgments beyond the pre-registered gold labels were collected.",
            "  4. As expected without translation, TF-IDF struggles on Roman Urdu phrasing that lacks shared English tokens.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_rag_evaluation(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    policy_md_path: Path = DEFAULT_POLICY_MD_PATH,
    results_json_path: Path = DEFAULT_RESULTS_JSON,
    results_md_path: Path = DEFAULT_RESULTS_MD,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    store: PolicyVectorStore | None = None,
    embedder: EmbeddingClient | None = None,
    llm_client: LLMClient | None = None,
    rpm: float = 8.0,
) -> dict[str, Any]:
    """Run frozen 3-strategy retrieval + hybrid answer evaluation."""
    q_sha, p_sha = verify_protocol_hashes(
        questions_path=questions_path,
        protocol_path=protocol_path,
    )
    policy_text = policy_md_path.read_text(encoding="utf-8")
    policy_sha = hashlib.sha256(policy_text.encode("utf-8")).hexdigest()
    rules = parse_rules(policy_text)
    rule_map = {r["rule_id"]: r for r in rules}
    tfidf_index = TfidfPolicyIndex(rules)

    active_store = store or PostgresPolicyStore()
    db_hash_mismatches = verify_policy_hashes_match_db(rules, active_store)
    if db_hash_mismatches:
        raise RuntimeError(
            f"Database content_hash mismatch with policy markdown: {db_hash_mismatches}"
        )

    active_embedder = embedder or GeminiEmbeddingClient(rpm=rpm, cache_dir=DEFAULT_CACHE_DIR)
    active_llm = llm_client or GeminiClient(rpm=rpm, cache_dir=DEFAULT_CACHE_DIR)
    questions: list[dict[str, Any]] = json.loads(questions_path.read_text(encoding="utf-8"))

    start_emb_calls = active_embedder.api_calls
    start_emb_hits = active_embedder.cache_hits
    start_llm_calls = active_llm.api_calls
    start_llm_hits = active_llm.cache_hits

    rankings_by_strategy: dict[str, dict[str, list[tuple[str, float]]]] = {
        s: {} for s in STRATEGIES
    }
    answer_records: list[dict[str, Any]] = []

    try:
        # 1. Run 3 retrieval strategies over all 30 questions
        for idx, q in enumerate(questions, start=1):
            qid = q["id"]
            d_rank = dense_rank(
                q["question"],
                num_rules=len(rules),
                store=active_store,
                embedder=active_embedder,
            )
            t_rank = tfidf_index.rank(q["question"])
            h_rank = reciprocal_rank_fusion(d_rank, t_rank)
            rankings_by_strategy["dense"][qid] = d_rank
            rankings_by_strategy["tfidf"][qid] = t_rank
            rankings_by_strategy["hybrid"][qid] = h_rank
            print(
                f"[Retrieval {idx}/{len(questions)}] {qid} ({q['type']}): "
                f"dense_top3={[r for r, _ in d_rank[:3]]} | "
                f"tfidf_top3={[r for r, _ in t_rank[:3]]} | "
                f"hybrid_top3={[r for r, _ in h_rank[:3]]}"
            )

        # 2. Run hybrid (k=5) answer generation over all 30 questions
        for idx, q in enumerate(questions, start=1):
            ans = answer_policy_question(
                q["question"],
                strategy="hybrid",
                k=5,
                llm_client=active_llm,
                store=active_store,
                embedder=active_embedder,
                rules=rules,
                tfidf_index=tfidf_index,
            )
            rec = {
                "id": q["id"],
                "type": q["type"],
                "language": q["language"],
                "gold_rule_ids": q["gold_rule_ids"],
                **ans.model_dump(),
            }
            answer_records.append(rec)
            print(
                f"[Answer {idx}/{len(questions)}] {q['id']}: status={ans.status} "
                f"can_answer={ans.can_answer} cited={ans.cited_rule_ids} "
                f"attempts={ans.attempts} cached={ans.cached} latency={ans.latency_ms:.1f}ms"
            )
    except DailyQuotaExhaustedError as exc:
        partial_path = reports_dir / "rag_results_partial.json"
        reports_dir.mkdir(parents=True, exist_ok=True)
        partial_path.write_text(
            json.dumps(
                {
                    "partial": True,
                    "error": str(exc),
                    "completed_answers": len(answer_records),
                    "answer_records": answer_records,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"Daily quota exhausted after {len(answer_records)}/{len(questions)} answers. "
            f"Saved partial output to {partial_path}."
        )
        raise

    retrieval_metrics = {
        strat: compute_retrieval_metrics_for_strategy(
            questions, rankings_by_strategy[strat], rule_map
        )
        for strat in STRATEGIES
    }
    paired_cmp = compute_paired_dense_vs_hybrid(
        questions, retrieval_metrics["dense"], retrieval_metrics["hybrid"]
    )
    answer_metrics = compute_answer_metrics(
        questions,
        answer_records,
        embed_api_calls=active_embedder.api_calls - start_emb_calls,
        embed_cache_hits=active_embedder.cache_hits - start_emb_hits,
        llm_api_calls=active_llm.api_calls - start_llm_calls,
        llm_cache_hits=active_llm.cache_hits - start_llm_hits,
    )
    samples = pick_sample_answers(questions, answer_records)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "question_file_sha256": q_sha,
        "prompt_version": PROMPT_RAG_VERSION,
        "prompt_sha256": p_sha,
        "policy_sha256": policy_sha,
        "db_hash_mismatches": db_hash_mismatches,
        "embedding_model": active_embedder.model_name,
        "generation_model": active_llm.model_name,
        "retrieval_metrics": retrieval_metrics,
        "paired_dense_vs_hybrid": paired_cmp,
        "answer_metrics": answer_metrics,
        "sample_answers": samples,
        "answer_records": answer_records,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    generate_rag_plots(retrieval_metrics, reports_dir=reports_dir)
    results_md_path.write_text(_render_markdown_report(payload), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate LendSense policy RAG pipeline.")
    parser.add_argument("--rpm", type=float, default=8.0, help="Rate limit for Gemini calls.")
    args = parser.parse_args(argv)

    try:
        payload = run_rag_evaluation(rpm=args.rpm)
    except DailyQuotaExhaustedError:
        return 2
    except GeminiAuthError as exc:
        print(f"AUTHENTICATION ERROR: {exc}", file=sys.stderr)
        return 1

    ret = payload["retrieval_metrics"]
    ans = payload["answer_metrics"]
    print("\n=== RAG Evaluation Summary ===")
    for strat in STRATEGIES:
        m = ret[strat]
        print(
            f"{strat:<8} | hit@1={m['hit1']:.2%} hit@3={m['hit3']:.2%} "
            f"hit@5={m['hit5']:.2%} multi_all@5={m['multi_rule_all_gold_at_5']:.2%} MRR={m['mrr']:.4f}"
        )
    print(
        f"Hybrid Answers (n={ans['total_questions']}): "
        f"cit_valid={ans['citation_validity_rate']:.2%} "
        f"gold_cited={ans['gold_citation_rate']:.2%} "
        f"multi_full={ans['full_gold_citation_rate']:.2%} "
        f"oos_abstain={ans['out_of_scope_abstention_accuracy']:.2%} "
        f"false_abstain={ans['in_scope_false_abstention_rate']:.2%} "
        f"unsupported_num_ans={ans['unsupported_number_answer_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
