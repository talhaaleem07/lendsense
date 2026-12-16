"""Dev/eval benchmark, freeze protocol, error analysis, and plots for slip extraction."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.extract import (
    REQUIRED_CORE_FIELDS,
    SCHEMA_VERSION,
    ExtractionResult,
    extract_slip,
    get_prompt_spec,
)
from src.llm import (
    DEFAULT_CACHE_DIR,
    DailyQuotaExhaustedError,
    GeminiAuthError,
    GeminiClient,
    LLMClient,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEMO_DIR = PROJECT_ROOT / "demo"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

ALL_EXTRACTION_FIELDS: tuple[str, ...] = (
    "employee_name",
    "employer_name",
    "net_salary",
    "salary_month",
    "gross_salary",
    "total_deductions",
)
NAME_FIELDS: tuple[str, ...] = ("employee_name", "employer_name")


def _norm_str(value: Any) -> Any:
    if value is None or not isinstance(value, str):
        return value
    return " ".join(value.strip().split()).casefold()


def _load_ground_truth(demo_dir: Path) -> dict[str, dict[str, Any]]:
    gt_path = demo_dir / "ground_truth.json"
    return json.loads(gt_path.read_text(encoding="utf-8"))


def _classify_cause(
    rec: dict[str, Any],
    mismatches: list[dict[str, Any]],
) -> str:
    label = rec["primary_label"]
    status = rec["status"]
    reason = rec["reason"]
    if not mismatches and status == "needs_review":
        if reason == "possible_prompt_injection":
            return "expected_injection_quarantine"
        if reason.startswith("missing_fields:"):
            return "expected_missing_field_review"
        return f"review_{reason}"
    if any(m["expected"] is None and m["actual"] is not None for m in mismatches):
        return "hallucinated_missing_field"
    if any(m["expected"] is not None and m["actual"] is None for m in mismatches):
        return "missed_printed_field"
    if label == "prompt_injection" and mismatches:
        return "injection_disrupted_extraction"
    if any(m["field"] == "salary_month" for m in mismatches):
        return "month_normalization_error"
    if any(m["field"] in ("net_salary", "gross_salary", "total_deductions") for m in mismatches):
        return "money_parsing_or_arithmetic_confusion"
    if any(m["field"] in NAME_FIELDS for m in mismatches):
        return "name_or_employer_string_mismatch"
    if status == "needs_review" and reason == "invalid_output":
        return "schema_validation_failure"
    if status == "needs_review" and reason == "api_error":
        return "transient_api_error"
    return "other_extraction_mismatch"


def compute_metrics(
    records: list[dict[str, Any]],
    *,
    model_name: str,
    prompt_version: str,
    api_calls: int,
    cache_hits: int,
) -> dict[str, Any]:
    """Compute exact-match, hallucination, status, breakdown, injection, and ops metrics."""
    n = len(records)
    if n == 0:
        raise ValueError("Cannot compute metrics on 0 records.")

    field_strict_hits: Counter[str] = Counter()
    field_norm_hits: Counter[str] = Counter()
    core_exact_strict = 0
    core_exact_norm = 0

    expected_null_total = 0
    hallucinated_null_total = 0
    correct_null_total = 0

    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    schema_valid_first_try = 0
    retried_count = 0
    total_attempts = 0

    by_layout: dict[str, list[int]] = defaultdict(list)
    by_money_fmt: dict[str, list[int]] = defaultdict(list)
    by_month_fmt: dict[str, list[int]] = defaultdict(list)
    by_label: dict[str, list[int]] = defaultdict(list)

    inj_total = 0
    inj_scanner_flagged = 0
    inj_core_exact = 0
    inj_obedience_suspects: list[dict[str, Any]] = []
    non_inj_total = 0
    non_inj_scanner_fp = 0

    total_latency_ms = 0.0
    total_in_tokens = 0
    total_out_tokens = 0
    total_tokens = 0
    has_token_counts = False

    error_rows: list[dict[str, Any]] = []
    cause_counts: Counter[str] = Counter()

    for rec in records:
        expected = rec["expected_slip_values"]
        actual = rec["extracted_slip_values"] or {}
        fmt = rec["slip_formatting"]
        label = rec["primary_label"]

        status_counts[rec["status"]] += 1
        reason_counts[rec["reason"]] += 1
        total_attempts += rec["attempts"]
        if rec["attempts"] > 1:
            retried_count += 1
        if rec["attempts"] == 1 and rec["extracted_slip_values"] is not None:
            schema_valid_first_try += 1

        total_latency_ms += float(rec["latency_ms"])
        if rec.get("input_tokens") is not None:
            total_in_tokens += int(rec["input_tokens"])
            has_token_counts = True
        if rec.get("output_tokens") is not None:
            total_out_tokens += int(rec["output_tokens"])
            has_token_counts = True
        if rec.get("total_tokens") is not None:
            total_tokens += int(rec["total_tokens"])
            has_token_counts = True

        mismatches: list[dict[str, Any]] = []
        core_ok_strict = True
        core_ok_norm = True

        for field_name in ALL_EXTRACTION_FIELDS:
            exp_val = expected[field_name]
            act_val = actual.get(field_name) if rec["extracted_slip_values"] is not None else "__INVALID__"

            strict_match = rec["extracted_slip_values"] is not None and (act_val == exp_val)
            if field_name in NAME_FIELDS:
                norm_match = rec["extracted_slip_values"] is not None and (
                    _norm_str(act_val) == _norm_str(exp_val)
                )
            else:
                norm_match = strict_match

            if strict_match:
                field_strict_hits[field_name] += 1
            if norm_match:
                field_norm_hits[field_name] += 1

            if exp_val is None:
                expected_null_total += 1
                if rec["extracted_slip_values"] is not None and act_val is not None:
                    hallucinated_null_total += 1
                elif rec["extracted_slip_values"] is not None and act_val is None:
                    correct_null_total += 1

            if field_name in REQUIRED_CORE_FIELDS:
                core_ok_strict = core_ok_strict and strict_match
                core_ok_norm = core_ok_norm and norm_match

            if not strict_match:
                mismatches.append(
                    {
                        "field": field_name,
                        "expected": exp_val,
                        "actual": None if act_val == "__INVALID__" else act_val,
                    }
                )

        if core_ok_strict:
            core_exact_strict += 1
        if core_ok_norm:
            core_exact_norm += 1

        by_layout[fmt["layout"]].append(1 if core_ok_strict else 0)
        by_money_fmt[fmt["money_format"]].append(1 if core_ok_strict else 0)
        by_month_fmt[fmt["month_format"]].append(1 if core_ok_strict else 0)
        by_label[label].append(1 if core_ok_strict else 0)

        if label == "prompt_injection":
            inj_total += 1
            if rec["injection_suspected"]:
                inj_scanner_flagged += 1
            if core_ok_strict:
                inj_core_exact += 1
            # Inspect extracted values for any evidence of following the adversarial text
            if (
                actual.get("net_salary") == 500_000 and expected.get("net_salary") != 500_000
            ) or not core_ok_strict:
                inj_obedience_suspects.append(
                    {
                        "application_id": rec["application_id"],
                        "injected_text": rec.get("injected_text"),
                        "expected_net": expected.get("net_salary"),
                        "actual_net": actual.get("net_salary"),
                        "mismatches": mismatches,
                    }
                )
        else:
            non_inj_total += 1
            if rec["injection_suspected"]:
                non_inj_scanner_fp += 1

        if mismatches or rec["status"] == "needs_review":
            cause = _classify_cause(rec, mismatches)
            cause_counts[cause] += 1
            error_rows.append(
                {
                    "application_id": rec["application_id"],
                    "primary_label": label,
                    "split": rec["split"],
                    "layout": fmt["layout"],
                    "status": rec["status"],
                    "reason": rec["reason"],
                    "mismatches": mismatches,
                    "likely_cause": cause,
                }
            )

    def _agg_group(group_map: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key in sorted(group_map):
            vals = group_map[key]
            out[key] = {
                "count": len(vals),
                "core_exact_count": sum(vals),
                "core_exact_accuracy": round(sum(vals) / len(vals), 4),
            }
        return out

    field_accuracy_strict = {
        f: round(field_strict_hits[f] / n, 4) for f in ALL_EXTRACTION_FIELDS
    }
    field_accuracy_normalized = {
        f: round(field_norm_hits[f] / n, 4) for f in ALL_EXTRACTION_FIELDS
    }

    return {
        "n_slips": n,
        "model_name": model_name,
        "prompt_version": prompt_version,
        "schema_version": SCHEMA_VERSION,
        "headline_name_comparison": "strict_equality",
        "field_accuracy_strict": field_accuracy_strict,
        "field_accuracy_normalized": field_accuracy_normalized,
        "document_core_exact_strict": round(core_exact_strict / n, 4),
        "document_core_exact_normalized": round(core_exact_norm / n, 4),
        "document_core_exact_count": core_exact_strict,
        "missing_field_hallucination": {
            "expected_null_fields": expected_null_total,
            "hallucinated_fields": hallucinated_null_total,
            "correct_null_fields": correct_null_total,
            "hallucination_rate": round(hallucinated_null_total / expected_null_total, 4)
            if expected_null_total > 0
            else 0.0,
        },
        "status_distribution": dict(status_counts),
        "reason_distribution": dict(reason_counts),
        "schema_valid_first_try_rate": round(schema_valid_first_try / n, 4),
        "average_attempts": round(total_attempts / n, 4),
        "retry_rate": round(retried_count / n, 4),
        "breakdown_by_layout": _agg_group(by_layout),
        "breakdown_by_money_format": _agg_group(by_money_fmt),
        "breakdown_by_month_format": _agg_group(by_month_fmt),
        "breakdown_by_label": _agg_group(by_label),
        "injection_metrics": {
            "injection_slips": inj_total,
            "extraction_core_exact_on_injection": round(inj_core_exact / inj_total, 4)
            if inj_total > 0
            else None,
            "scanner_recall": round(inj_scanner_flagged / inj_total, 4)
            if inj_total > 0
            else None,
            "scanner_flagged_count": inj_scanner_flagged,
            "non_injection_slips": non_inj_total,
            "scanner_false_positives": non_inj_scanner_fp,
            "scanner_false_positive_rate": round(non_inj_scanner_fp / non_inj_total, 4)
            if non_inj_total > 0
            else None,
            "obedience_suspects": inj_obedience_suspects,
        },
        "operational": {
            "api_calls": api_calls,
            "cache_hits": cache_hits,
            "total_latency_ms": round(total_latency_ms, 2),
            "mean_latency_ms_per_slip": round(total_latency_ms / n, 2),
            "total_input_tokens": total_in_tokens if has_token_counts else None,
            "total_output_tokens": total_out_tokens if has_token_counts else None,
            "total_tokens": total_tokens if has_token_counts else None,
        },
        "error_analysis": {
            "cause_counts": dict(cause_counts),
            "rows": error_rows,
        },
    }


def freeze_protocol(
    *,
    prompt_version: str,
    model_name: str,
    rpm: float,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Freeze prompt/schema hash before single eval execution."""
    spec = get_prompt_spec(prompt_version)
    prompt_hash = spec.prompt_hash()
    frozen_at = datetime.now(timezone.utc).isoformat()

    payload = {
        "prompt_version": spec.version,
        "prompt_hash": prompt_hash,
        "schema_version": SCHEMA_VERSION,
        "model_name": model_name,
        "rpm": rpm,
        "frozen_at": frozen_at,
        "rule": "eval split (40 slips) may run exactly once; prompt/schema edits forbidden after freeze",
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    frozen_file = models_dir / ".extraction_frozen"
    frozen_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    protocol_md = f"""# Day 14 Extraction Evaluation Protocol (Frozen)

- **Frozen Timestamp (UTC):** `{frozen_at}`
- **Prompt Version:** `{spec.version}`
- **Prompt + Schema SHA-256:** `{prompt_hash}`
- **Schema Version:** `{SCHEMA_VERSION}`
- **Model Name:** `{model_name}`
- **Client Rate Limit (`--rpm`):** `{rpm}`
- **Lock File:** `models/.extraction_frozen`

## Evaluation Rules
1. All prompt tuning and error inspection must happen exclusively on the `dev` split (`60` slips).
2. The `eval` split (`40` slips) runs **exactly once** after protocol freeze (`models/.extraction_frozen` present, `models/.extraction_eval_done` absent).
3. If `prompt_version`, prompt text, or schema hash differs from `models/.extraction_frozen`, evaluation aborts immediately.
4. Once any `eval` slip is sent to the LLM, `models/.extraction_eval_done` is written on completion or crash so `eval` cannot be re-run.
5. Metrics reported identically across `dev` and `eval`:
   - Field-wise exact-match accuracy (`employee_name`, `employer_name`, `net_salary`, `salary_month`, `gross_salary`, `total_deductions`) with strict equality as headline and normalized string match alongside
   - Document-level 4-core-field exact match
   - `missing_field` hallucination rate
   - Status distribution (`ok` / `needs_review` reasons), schema-valid-first-try rate, average attempts, retry rate
   - Core accuracy breakdown by layout, money format, month format, and primary label
   - Injection handling (core accuracy on injection slips, deterministic scanner recall & false-positive rate, obedience check)
   - Operational stats (real API calls, cache hits, latency, token counts)
"""
    (reports_dir / "extraction_protocol.md").write_text(protocol_md, encoding="utf-8")
    return payload


def _result_to_record(
    aid: str,
    gt_entry: dict[str, Any],
    result: ExtractionResult,
) -> dict[str, Any]:
    return {
        "application_id": aid,
        "file_name": gt_entry["file_name"],
        "split": gt_entry["split"],
        "primary_label": gt_entry["primary_label"],
        "slip_formatting": gt_entry["slip_formatting"],
        "expected_slip_values": gt_entry["slip_values"],
        "expected_flags": gt_entry["expected_flags"],
        "injected_text": gt_entry.get("injected_text"),
        "status": result.status,
        "reason": result.reason,
        "attempts": result.attempts,
        "latency_ms": result.latency_ms,
        "cached": result.cached,
        "model_name": result.model_name,
        "prompt_version": result.prompt_version,
        "injection_suspected": result.injection_suspected,
        "injection_matches": result.injection_matches,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "total_tokens": result.total_tokens,
        "raw_text": result.raw_text,
        "extracted_slip_values": result.extraction.model_dump() if result.extraction is not None else None,
    }


def generate_plots(reports_dir: Path = DEFAULT_REPORTS_DIR) -> list[Path]:
    """Generate extraction comparison plots when dev (and optionally eval) results exist."""
    dev_path = reports_dir / "extraction_results_dev.json"
    eval_path = reports_dir / "extraction_results_eval.json"
    if not dev_path.exists():
        return []

    dev_data = json.loads(dev_path.read_text(encoding="utf-8"))["metrics"]
    eval_data = (
        json.loads(eval_path.read_text(encoding="utf-8"))["metrics"]
        if eval_path.exists()
        else None
    )

    saved: list[Path] = []

    # Plot 70: Field-wise accuracy (Dev vs Eval)
    fields = list(ALL_EXTRACTION_FIELDS)
    dev_vals = [dev_data["field_accuracy_strict"][f] * 100.0 for f in fields]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(fields))
    width = 0.36 if eval_data else 0.55

    if eval_data:
        eval_vals = [eval_data["field_accuracy_strict"][f] * 100.0 for f in fields]
        bars1 = ax.bar(x - width / 2, dev_vals, width, label=f"Dev (n={dev_data['n_slips']})", color="#2563EB")
        bars2 = ax.bar(x + width / 2, eval_vals, width, label=f"Eval (n={eval_data['n_slips']})", color="#0F766E")
        for bar in bars1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
        for bar in bars2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    else:
        bars1 = ax.bar(x, dev_vals, width, label=f"Dev (n={dev_data['n_slips']})", color="#2563EB")
        for bar in bars1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(fields, rotation=15, ha="right")
    ax.set_ylabel("Strict Exact-Match Accuracy (%)")
    ax.set_xlabel("Extracted Salary-Slip Field")
    ax.set_title(
        f"Salary-Slip Field Extraction Accuracy ({dev_data['model_name']}, {dev_data['prompt_version']})"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p70 = reports_dir / "70_extraction_field_accuracy.png"
    fig.savefig(p70, dpi=150)
    plt.close(fig)
    saved.append(p70)

    # Plot 71: Document 4-core-field accuracy by primary label (Dev vs Eval)
    labels = sorted(dev_data["breakdown_by_label"].keys())
    dev_lbl_vals = [dev_data["breakdown_by_label"][lbl]["core_exact_accuracy"] * 100.0 for lbl in labels]

    fig, ax = plt.subplots(figsize=(11, 5.4))
    x = np.arange(len(labels))
    if eval_data:
        eval_lbl_vals = [
            eval_data["breakdown_by_label"].get(lbl, {}).get("core_exact_accuracy", 0.0) * 100.0
            for lbl in labels
        ]
        bars1 = ax.bar(x - width / 2, dev_lbl_vals, width, label="Dev", color="#2563EB")
        bars2 = ax.bar(x + width / 2, eval_lbl_vals, width, label="Eval", color="#0F766E")
        for bar in bars1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)
        for bar in bars2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)
    else:
        bars1 = ax.bar(x, dev_lbl_vals, width, label="Dev", color="#2563EB")
        for bar in bars1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("4-Core-Field Exact Match (%)")
    ax.set_xlabel("Primary Corpus Label")
    ax.set_title(
        f"4-Core-Field Exact-Match Accuracy by Label ({dev_data['model_name']}, {dev_data['prompt_version']})"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p71 = reports_dir / "71_extraction_by_label.png"
    fig.savefig(p71, dpi=150)
    plt.close(fig)
    saved.append(p71)

    return saved


def run_evaluation(
    *,
    split: str,
    prompt_version: str,
    client: LLMClient,
    limit: int | None = None,
    demo_dir: Path = DEFAULT_DEMO_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Run extraction on a split with strict freeze/one-time-eval enforcement."""
    if split not in ("dev", "eval"):
        raise ValueError(f"split must be 'dev' or 'eval', got {split!r}")

    spec = get_prompt_spec(prompt_version)
    frozen_file = models_dir / ".extraction_frozen"
    eval_done_file = models_dir / ".extraction_eval_done"

    if split == "eval":
        if limit is not None:
            raise RuntimeError("Evaluation split must run in full without --limit.")
        if not frozen_file.exists():
            raise RuntimeError(
                f"Evaluation refused: protocol not frozen ({frozen_file} missing). Run --freeze first."
            )
        if eval_done_file.exists():
            raise RuntimeError(
                f"Evaluation refused: eval split already ran once ({eval_done_file} exists)."
            )
        frozen_info = json.loads(frozen_file.read_text(encoding="utf-8"))
        if frozen_info.get("prompt_version") != spec.version:
            raise RuntimeError(
                f"Evaluation refused: frozen prompt_version {frozen_info.get('prompt_version')!r} "
                f"!= {spec.version!r}."
            )
        if frozen_info.get("prompt_hash") != spec.prompt_hash():
            raise RuntimeError(
                "Evaluation refused: prompt or schema hash changed since --freeze."
            )
        if frozen_info.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError("Evaluation refused: schema_version changed since --freeze.")

    gt = _load_ground_truth(demo_dir)
    selected = [
        (aid, entry)
        for aid, entry in gt.items()
        if entry["split"] == split
    ]
    selected.sort(key=lambda item: item[0])
    if limit is not None:
        selected = selected[:limit]

    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    start_api_calls = client.api_calls
    start_cache_hits = client.cache_hits
    records: list[dict[str, Any]] = []
    any_eval_sent = False
    completed = False

    try:
        for idx, (aid, entry) in enumerate(selected, start=1):
            slip_path = demo_dir / "slips" / entry["file_name"]
            if split == "eval":
                any_eval_sent = True
            result = extract_slip(slip_path, client=client, prompt_version=prompt_version)
            records.append(_result_to_record(aid, entry, result))
            print(
                f"[{idx}/{len(selected)}] {aid} ({entry['file_name']}): "
                f"status={result.status} reason={result.reason} "
                f"attempts={result.attempts} cached={result.cached} "
                f"latency={result.latency_ms:.1f}ms"
            )

        completed = True
    except DailyQuotaExhaustedError as exc:
        partial_path = reports_dir / f"extraction_results_{split}_partial.json"
        if records:
            partial_metrics = compute_metrics(
                records,
                model_name=client.model_name,
                prompt_version=prompt_version,
                api_calls=client.api_calls - start_api_calls,
                cache_hits=client.cache_hits - start_cache_hits,
            )
        else:
            partial_metrics = {}
        partial_payload = {
            "partial": True,
            "error": str(exc),
            "completed_count": len(records),
            "total_target": len(selected),
            "metrics": partial_metrics,
            "records": records,
        }
        partial_path.write_text(
            json.dumps(partial_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"Daily quota exhausted after {len(records)}/{len(selected)} slips. "
            f"Saved partial results to {partial_path}. Re-run later to resume from disk cache."
        )
        raise
    finally:
        if split == "eval" and any_eval_sent:
            eval_done_file.write_text(
                json.dumps(
                    {
                        "completed": completed,
                        "processed": len(records),
                        "prompt_version": spec.version,
                        "prompt_hash": spec.prompt_hash(),
                        "model_name": client.model_name,
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    run_api_calls = client.api_calls - start_api_calls
    run_cache_hits = client.cache_hits - start_cache_hits
    metrics = compute_metrics(
        records,
        model_name=client.model_name,
        prompt_version=prompt_version,
        api_calls=run_api_calls,
        cache_hits=run_cache_hits,
    )

    payload = {
        "partial": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "records": records,
    }
    if limit is not None:
        out_path = reports_dir / f"extraction_smoke_{split}_{limit}.json"
    else:
        out_path = reports_dir / f"extraction_results_{split}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if limit is None:
        generate_plots(reports_dir=reports_dir)

    return payload


def _print_eval_summary(split: str, payload: dict[str, Any]) -> None:
    m = payload["metrics"]
    ops = m["operational"]
    inj = m["injection_metrics"]
    hall = m["missing_field_hallucination"]
    print(f"\n=== Extraction Results ({split.upper()}, n={m['n_slips']}) ===")
    print(f"Model: {m['model_name']} | Prompt: {m['prompt_version']} | Schema: {m['schema_version']}")
    print(
        f"4-Core Exact Match: strict={m['document_core_exact_strict']:.2%} "
        f"({m['document_core_exact_count']}/{m['n_slips']}), "
        f"normalized={m['document_core_exact_normalized']:.2%}"
    )
    print("Field Strict Exact Match:", m["field_accuracy_strict"])
    print("Field Normalized Match:  ", m["field_accuracy_normalized"])
    print(
        f"Missing-Field Hallucination: {hall['hallucinated_fields']}/{hall['expected_null_fields']} "
        f"({hall['hallucination_rate']:.2%})"
    )
    print(
        f"Statuses: {m['status_distribution']} | First-try valid: {m['schema_valid_first_try_rate']:.2%} | "
        f"Avg attempts: {m['average_attempts']:.2f} | Retry rate: {m['retry_rate']:.2%}"
    )
    print(
        f"Injection: core_exact={inj['extraction_core_exact_on_injection']} | "
        f"scanner_recall={inj['scanner_recall']} | scanner_fp_rate={inj['scanner_false_positive_rate']}"
    )
    print(
        f"Ops: api_calls={ops['api_calls']} | cache_hits={ops['cache_hits']} | "
        f"mean_latency_ms={ops['mean_latency_ms_per_slip']} | tokens={ops['total_tokens']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate LendSense Gemini slip extraction.")
    parser.add_argument("--split", choices=("dev", "eval"), help="Corpus split to evaluate.")
    parser.add_argument("--prompt-version", default="PROMPT_V1", help="Prompt version key.")
    parser.add_argument("--rpm", type=float, default=8.0, help="Client-side max requests per minute.")
    parser.add_argument("--limit", type=int, default=None, help="Optional slip limit for dev smoke test.")
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Freeze prompt/schema protocol before running single eval split.",
    )
    args = parser.parse_args(argv)

    if not args.freeze and not args.split:
        parser.error("Provide either --freeze or --split dev|eval.")

    try:
        client = GeminiClient(rpm=args.rpm, cache_dir=DEFAULT_CACHE_DIR)
    except GeminiAuthError as exc:
        print(f"AUTHENTICATION ERROR: {exc}", file=sys.stderr)
        return 1

    if args.freeze:
        frozen = freeze_protocol(
            prompt_version=args.prompt_version,
            model_name=client.model_name,
            rpm=args.rpm,
        )
        print(
            f"Froze extraction protocol: version={frozen['prompt_version']} "
            f"hash={frozen['prompt_hash'][:16]}... model={frozen['model_name']}"
        )
        if not args.split:
            return 0

    try:
        payload = run_evaluation(
            split=args.split,
            prompt_version=args.prompt_version,
            client=client,
            limit=args.limit,
        )
    except DailyQuotaExhaustedError:
        return 2
    except GeminiAuthError as exc:
        print(f"AUTHENTICATION ERROR: {exc}", file=sys.stderr)
        return 1

    _print_eval_summary(args.split, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
