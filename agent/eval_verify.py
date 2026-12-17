"""Deterministic verify-node evaluation (strict dev/eval discipline) and 100-app zone audit."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from agent.nodes import AgentRuntime, score_node, verify_extraction_against_form
from agent.params import (
    DEFAULT_APPLICATION_DATE,
    DEFAULT_POLICY_MD_PATH,
    DEFAULT_POLICY_THRESHOLDS_PATH,
    PolicyParams,
    load_policy_params,
)
from src.policy_docs import parse_rules

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_APPLICATIONS_PATH = PROJECT_ROOT / "demo" / "applications.json"
DEFAULT_GROUND_TRUTH_PATH = PROJECT_ROOT / "demo" / "ground_truth.json"
DEFAULT_EXTRACT_DEV_PATH = PROJECT_ROOT / "reports" / "extraction_results_dev.json"
DEFAULT_EXTRACT_EVAL_PATH = PROJECT_ROOT / "reports" / "extraction_results_eval.json"

DEFAULT_VERIFY_FROZEN_PATH = PROJECT_ROOT / "models" / ".verify_frozen"
DEFAULT_VERIFY_DONE_PATH = PROJECT_ROOT / "models" / ".verify_eval_done"
DEFAULT_VERIFY_PROTOCOL_MD_PATH = PROJECT_ROOT / "reports" / "verify_protocol.md"
DEFAULT_VERIFY_DEV_OUT = PROJECT_ROOT / "reports" / "verify_results_dev.json"
DEFAULT_VERIFY_EVAL_OUT = PROJECT_ROOT / "reports" / "verify_results_eval.json"
DEFAULT_ZONES_OUT = PROJECT_ROOT / "reports" / "demo_zone_distribution.json"

VERIFY_FLAGS: tuple[str, ...] = (
    "income_mismatch",
    "employer_mismatch",
    "name_mismatch",
    "stale_document",
    "arithmetic_inconsistent",
    "missing_field",
    "injection_present",
)


class VerifyProtocolError(RuntimeError):
    """Raised when verify eval violates dev/freeze/once discipline."""


def build_verify_protocol_payload(
    params: PolicyParams,
    application_date: str = DEFAULT_APPLICATION_DATE,
) -> dict[str, Any]:
    """Return canonical JSON-serializable settings hashed for freeze verification."""
    params_dict = asdict(params)
    params_dict["permitted_loan_terms_months"] = list(params.permitted_loan_terms_months)
    return {
        "protocol_version": "verify_v1",
        "application_date": application_date,
        "conservative_r42_reading": True,
        "params": params_dict,
    }


def compute_verify_protocol_hash(
    params: PolicyParams,
    application_date: str = DEFAULT_APPLICATION_DATE,
) -> str:
    """Compute SHA-256 over the exact verify parameters and application date."""
    payload = build_verify_protocol_payload(params, application_date)
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cached_extractions(
    dev_path: Path = DEFAULT_EXTRACT_DEV_PATH,
    eval_path: Path = DEFAULT_EXTRACT_EVAL_PATH,
) -> dict[str, dict[str, Any]]:
    """Load Day 14 cached extraction outputs keyed by application_id."""
    combined: dict[str, dict[str, Any]] = {}
    for p in (dev_path, eval_path):
        if not Path(p).exists():
            continue
        payload = json.loads(Path(p).read_text(encoding="utf-8"))
        for rec in payload.get("records", []):
            app_id = rec["application_id"]
            combined[app_id] = {
                "status": rec.get("status", "needs_review"),
                "reason": rec.get("reason", ""),
                "extraction": rec.get("extracted_slip_values"),
                "attempts": rec.get("attempts", 1),
                "injection_suspected": bool(rec.get("injection_suspected", False)),
                "injection_matches": list(rec.get("injection_matches") or []),
            }
    return combined


def _diagnose_mismatch(
    *,
    app_id: str,
    primary_label: str,
    gt: dict[str, Any],
    ext: dict[str, Any],
    res: dict[str, Any],
    expected_set: set[str],
    predicted_set: set[str],
) -> str:
    missing = sorted(expected_set - predicted_set)
    extra = sorted(predicted_set - expected_set)
    parts: list[str] = []
    if extra:
        for flag in extra:
            if flag == "stale_document":
                fresh = res["per_check"].get("freshness", {})
                parts.append(
                    f"extra stale_document ({fresh.get('severity')}, months_old={fresh.get('months_old')}) "
                    f"for slip month {gt['slip_values'].get('salary_month')}"
                )
            elif flag == "income_mismatch":
                inc = res["per_check"].get("income_match", {})
                parts.append(
                    f"extra income_mismatch ({inc.get('severity')}, diff_pct={inc.get('diff_pct')})"
                )
            elif flag == "missing_field":
                comp = res["per_check"].get("completeness", {})
                parts.append(
                    f"extra missing_field (missing={comp.get('missing_fields')}, extract_reason={ext.get('reason')})"
                )
            else:
                parts.append(f"extra {flag}")
    if missing:
        parts.append(f"missed expected flag(s): {', '.join(missing)}")
    return "; ".join(parts) or f"mismatch on {app_id} ({primary_label})"


def evaluate_verify_split(
    split: str,
    *,
    params: PolicyParams,
    application_date: str = DEFAULT_APPLICATION_DATE,
    applications_path: Path = DEFAULT_APPLICATIONS_PATH,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH_PATH,
    extraction_dev_path: Path = DEFAULT_EXTRACT_DEV_PATH,
    extraction_eval_path: Path = DEFAULT_EXTRACT_EVAL_PATH,
    policy_md_path: Path = DEFAULT_POLICY_MD_PATH,
) -> dict[str, Any]:
    """Evaluate deterministic verify_extraction_against_form on dev or eval split."""
    if split not in ("dev", "eval"):
        raise ValueError(f"split must be 'dev' or 'eval', got {split!r}")

    apps_list = json.loads(Path(applications_path).read_text(encoding="utf-8"))
    apps_by_id = {a["application_id"]: a for a in apps_list}
    gt_by_id = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    extractions = load_cached_extractions(extraction_dev_path, extraction_eval_path)
    policy_rules = parse_rules(Path(policy_md_path).read_text(encoding="utf-8"))

    selected_ids = sorted(
        app_id for app_id, gt in gt_by_id.items() if gt.get("split") == split
    )

    records: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    exact_matches = 0
    label_counts: Counter[str] = Counter()
    label_exact: Counter[str] = Counter()

    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()

    # Confusion: (expected_set_str -> {predicted_set_str: count})
    set_confusion: dict[str, dict[str, int]] = {}
    # Flag-to-flag confusion: for each expected flag (or "clean"), how often each predicted flag fired (or "clean")
    flag_confusion: dict[str, dict[str, int]] = {}

    for app_id in selected_ids:
        app_rec = apps_by_id[app_id]
        gt = gt_by_id[app_id]
        ext = extractions.get(app_id)
        if ext is None:
            raise KeyError(f"No cached extraction found for {app_id} ({split}).")

        res = verify_extraction_against_form(
            form=app_rec,
            extraction_dict=ext,
            model_inputs=app_rec.get("model_inputs") or {},
            application_date=application_date,
            params=params,
            policy_rules=policy_rules,
        )

        expected_set = set(gt.get("expected_flags") or [])
        predicted_set = set(res.get("flag_names") or [])
        is_exact = expected_set == predicted_set

        label = gt["primary_label"]
        label_counts[label] += 1
        if is_exact:
            exact_matches += 1
            label_exact[label] += 1

        for flag in VERIFY_FLAGS:
            in_exp = flag in expected_set
            in_pred = flag in predicted_set
            if in_exp:
                support[flag] += 1
            if in_exp and in_pred:
                tp[flag] += 1
            elif not in_exp and in_pred:
                fp[flag] += 1
            elif in_exp and not in_pred:
                fn[flag] += 1

        exp_key = "+".join(sorted(expected_set)) if expected_set else "clean"
        pred_key = "+".join(sorted(predicted_set)) if predicted_set else "clean"
        set_confusion.setdefault(exp_key, {})
        set_confusion[exp_key][pred_key] = set_confusion[exp_key].get(pred_key, 0) + 1

        exp_tokens = sorted(expected_set) if expected_set else ["clean"]
        pred_tokens = sorted(predicted_set) if predicted_set else ["clean"]
        for ef in exp_tokens:
            flag_confusion.setdefault(ef, {})
            for pf in pred_tokens:
                flag_confusion[ef][pf] = flag_confusion[ef].get(pf, 0) + 1

        if not is_exact:
            cause = _diagnose_mismatch(
                app_id=app_id,
                primary_label=label,
                gt=gt,
                ext=ext,
                res=res,
                expected_set=expected_set,
                predicted_set=predicted_set,
            )
            mismatches.append(
                {
                    "application_id": app_id,
                    "primary_label": label,
                    "expected_flags": sorted(expected_set),
                    "predicted_flags": sorted(predicted_set),
                    "missing_expected": sorted(expected_set - predicted_set),
                    "extra_predicted": sorted(predicted_set - expected_set),
                    "slip_month": gt["slip_values"].get("salary_month"),
                    "form_income": app_rec.get("declared_monthly_income"),
                    "slip_net": gt["slip_values"].get("net_salary"),
                    "cause": cause,
                }
            )

        records.append(
            {
                "application_id": app_id,
                "primary_label": label,
                "expected_flags": sorted(expected_set),
                "predicted_flags": sorted(predicted_set),
                "exact_match": is_exact,
                "verified_net_salary": res["verified_net_salary"],
                "failed_eligibility_checks": [
                    f["check"] for f in res["eligibility_findings"] if not f["passed"]
                ],
            }
        )

    per_flag: dict[str, dict[str, Any]] = {}
    for flag in VERIFY_FLAGS:
        tp_v = tp[flag]
        fp_v = fp[flag]
        fn_v = fn[flag]
        prec = tp_v / (tp_v + fp_v) if (tp_v + fp_v) > 0 else 1.0
        rec_v = tp_v / (tp_v + fn_v) if (tp_v + fn_v) > 0 else 1.0
        f1 = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
        per_flag[flag] = {
            "support": support[flag],
            "tp": tp_v,
            "fp": fp_v,
            "fn": fn_v,
            "precision": round(prec, 4),
            "recall": round(rec_v, 4),
            "f1": round(f1, 4),
        }

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
    micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0

    by_label = {
        lbl: {
            "count": label_counts[lbl],
            "exact_match_count": label_exact[lbl],
            "exact_match_rate": round(label_exact[lbl] / label_counts[lbl], 4),
        }
        for lbl in sorted(label_counts)
    }

    n_total = len(selected_ids)
    return {
        "split": split,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "application_date": application_date,
        "protocol_hash": compute_verify_protocol_hash(params, application_date),
        "params": {
            "name_similarity_threshold": params.name_similarity_threshold,
            "employer_similarity_threshold": params.employer_similarity_threshold,
            "slip_fresh_max_months": params.slip_fresh_max_months,
            "slip_stale_over_months": params.slip_stale_over_months,
            "income_tolerance_pct": params.income_tolerance_pct,
            "income_escalation_pct": params.income_escalation_pct,
            "arithmetic_tolerance_pkr": params.arithmetic_tolerance_pkr,
        },
        "n_slips": n_total,
        "exact_set_match_count": exact_matches,
        "exact_set_match_rate": round(exact_matches / n_total, 4) if n_total else 0.0,
        "micro_precision": round(micro_prec, 4),
        "micro_recall": round(micro_rec, 4),
        "per_flag": per_flag,
        "by_label": by_label,
        "set_confusion": set_confusion,
        "flag_confusion": flag_confusion,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "records": records,
    }


def freeze_verify_protocol(
    *,
    params: PolicyParams,
    application_date: str = DEFAULT_APPLICATION_DATE,
    freeze_path: Path = DEFAULT_VERIFY_FROZEN_PATH,
    protocol_md_path: Path = DEFAULT_VERIFY_PROTOCOL_MD_PATH,
) -> str:
    """Freeze verify parameters before the single allowed eval run."""
    protocol_hash = compute_verify_protocol_hash(params, application_date)
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_payload = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "protocol_hash": protocol_hash,
        "settings": build_verify_protocol_payload(params, application_date),
    }
    freeze_path.write_text(json.dumps(freeze_payload, indent=2), encoding="utf-8")

    md = f"""# Verify Node Pre-Registered Protocol (Day 17)

- **Frozen at:** `{freeze_payload['frozen_at']}`
- **Protocol SHA-256:** `{protocol_hash}`
- **Application reference date:** `{application_date}`
- **Rule R-4.2 interpretation (conservative):**
  - `months_old in 0..{params.slip_fresh_max_months}` -> fresh (no flag)
  - `months_old > {params.slip_fresh_max_months}` and `<= {params.slip_stale_over_months}` -> raise `stale_document` (`R-4.2`, severity `outside_3_month_window`)
  - `months_old > {params.slip_stale_over_months}` -> raise `stale_document` (`R-4.2`, severity `stale_over_6_months`)
  - `months_old < 0` -> raise `stale_document` (`R-4.2`, severity `future_dated`)

## Frozen Thresholds & Parameters

| Parameter | Value | Governing Rule |
|---|---:|---|
| `name_similarity_threshold` | `{params.name_similarity_threshold}` | Code heuristic (dev-tuned) |
| `employer_similarity_threshold` | `{params.employer_similarity_threshold}` | Code heuristic (dev-tuned) |
| `slip_fresh_max_months` | `{params.slip_fresh_max_months}` | `R-4.2` |
| `slip_stale_over_months` | `{params.slip_stale_over_months}` | `R-4.2` |
| `income_tolerance_pct` | `{params.income_tolerance_pct}%` | `R-4.5` |
| `income_escalation_pct` | `{params.income_escalation_pct}%` | `R-4.6` |
| `arithmetic_tolerance_pkr` | `PKR {params.arithmetic_tolerance_pkr}` | `R-4.7` |

## Evaluation Discipline

1. Similarity thresholds may only be inspected/adjusted on `--split dev` (60 slips).
2. Eval (`--split eval`, 40 slips) runs **once** after freeze; `agent/eval_verify.py` refuses eval before freeze, refuses a second eval run, and aborts if the computed `protocol_hash` differs from the frozen hash.
3. Metrics reported per split: per-flag precision, recall, F1, exact-set match, flag confusion counts, and an explicit explanation of every mismatch.
"""
    protocol_md_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_md_path.write_text(md, encoding="utf-8")
    return protocol_hash


def run_verify_eval_with_guard(
    *,
    params: PolicyParams,
    application_date: str = DEFAULT_APPLICATION_DATE,
    freeze_path: Path = DEFAULT_VERIFY_FROZEN_PATH,
    done_path: Path = DEFAULT_VERIFY_DONE_PATH,
    out_json_path: Path | None = DEFAULT_VERIFY_EVAL_OUT,
    applications_path: Path = DEFAULT_APPLICATIONS_PATH,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH_PATH,
    extraction_dev_path: Path = DEFAULT_EXTRACT_DEV_PATH,
    extraction_eval_path: Path = DEFAULT_EXTRACT_EVAL_PATH,
    policy_md_path: Path = DEFAULT_POLICY_MD_PATH,
) -> dict[str, Any]:
    """Run verify eval strictly once under matching frozen protocol hash."""
    if not Path(freeze_path).exists():
        raise VerifyProtocolError(
            "Verify eval refused: protocol is not frozen yet. Run `--freeze` after dev tuning first."
        )
    if Path(done_path).exists():
        raise VerifyProtocolError(
            f"Verify eval refused: eval has already been run once (sentinel exists at {done_path})."
        )
    frozen = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    current_hash = compute_verify_protocol_hash(params, application_date)
    if current_hash != frozen.get("protocol_hash"):
        raise VerifyProtocolError(
            "Verify eval refused: current verify parameters do not match frozen protocol hash "
            f"(expected {frozen.get('protocol_hash')}, got {current_hash})."
        )

    res = evaluate_verify_split(
        "eval",
        params=params,
        application_date=application_date,
        applications_path=applications_path,
        ground_truth_path=ground_truth_path,
        extraction_dev_path=extraction_dev_path,
        extraction_eval_path=extraction_eval_path,
        policy_md_path=policy_md_path,
    )
    if out_json_path is not None:
        Path(out_json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json_path).write_text(json.dumps(res, indent=2), encoding="utf-8")

    Path(done_path).parent.mkdir(parents=True, exist_ok=True)
    Path(done_path).write_text(
        json.dumps(
            {
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "protocol_hash": current_hash,
                "exact_set_match_rate": res["exact_set_match_rate"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return res


def compute_demo_zone_distribution(
    *,
    params: PolicyParams | None = None,
    application_date: str = DEFAULT_APPLICATION_DATE,
    out_path: Path | None = DEFAULT_ZONES_OUT,
) -> dict[str, Any]:
    """Score all 100 demo applicants with cached extractions and report zone counts."""
    active_params = params or load_policy_params()
    apps_list = json.loads(DEFAULT_APPLICATIONS_PATH.read_text(encoding="utf-8"))
    apps_by_id = {a["application_id"]: a for a in apps_list}
    gt_by_id = json.loads(DEFAULT_GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    extractions = load_cached_extractions()
    policy_rules = parse_rules(DEFAULT_POLICY_MD_PATH.read_text(encoding="utf-8"))

    rt = AgentRuntime(params=active_params, policy_rules=policy_rules)
    zone_counts: Counter[str] = Counter()
    zone_by_label: dict[str, Counter[str]] = {}
    probs: list[float] = []
    rows: list[dict[str, Any]] = []

    for app_id in sorted(gt_by_id):
        app_rec = apps_by_id[app_id]
        gt = gt_by_id[app_id]
        ext = extractions[app_id]
        ver = verify_extraction_against_form(
            form=app_rec,
            extraction_dict=ext,
            model_inputs=app_rec.get("model_inputs") or {},
            application_date=application_date,
            params=active_params,
            policy_rules=policy_rules,
        )
        scored = score_node(
            {
                "form": app_rec,
                "verification": {
                    "verified_net_salary": ver["verified_net_salary"],
                    "flags": ver["flags"],
                    "flag_names": ver["flag_names"],
                },
                "model_inputs": app_rec.get("model_inputs") or {},
            },
            rt,
        )["score"]
        zone = scored["zone"]
        cal_p = float(scored["calibrated_probability"])
        probs.append(cal_p)
        zone_counts[zone] += 1
        lbl = gt["primary_label"]
        zone_by_label.setdefault(lbl, Counter())
        zone_by_label[lbl][zone] += 1
        rows.append(
            {
                "application_id": app_id,
                "split": gt["split"],
                "primary_label": lbl,
                "flags": ver["flag_names"],
                "failed_eligibility": [
                    e["check"] for e in ver["eligibility_findings"] if not e["passed"]
                ],
                "requested_loan_amount": app_rec["requested_loan_amount"],
                "raw_probability": round(float(scored["raw_probability"]), 6),
                "calibrated_probability": round(cal_p, 6),
                "zone": zone,
            }
        )

    out = {
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "n_applicants": len(rows),
        "thresholds": {
            "t_low": active_params.t_low,
            "t_high": active_params.t_high,
        },
        "zone_counts": dict(zone_counts),
        "probability_summary": {
            "min": round(float(min(probs)), 6),
            "p25": round(float(np.percentile(probs, 25)), 6),
            "median": round(float(np.median(probs)), 6),
            "mean": round(float(np.mean(probs)), 6),
            "p75": round(float(np.percentile(probs, 75)), 6),
            "max": round(float(max(probs)), 6),
        },
        "zone_by_label": {k: dict(v) for k, v in sorted(zone_by_label.items())},
        "applicants": rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _print_split_summary(res: dict[str, Any]) -> None:
    print(
        f"=== VERIFY {res['split'].upper()} ({res['n_slips']} slips) "
        f"[hash={res['protocol_hash'][:12]}...] ==="
    )
    print(
        f"Exact-set match: {res['exact_set_match_count']}/{res['n_slips']} "
        f"({res['exact_set_match_rate'] * 100:.1f}%) | "
        f"Micro P={res['micro_precision']:.4f} R={res['micro_recall']:.4f}"
    )
    print("\nPer-flag metrics:")
    for flag, m in res["per_flag"].items():
        print(
            f"  {flag:24s} support={m['support']:2d} tp={m['tp']:2d} fp={m['fp']:2d} "
            f"fn={m['fn']:2d} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}"
        )
    if res["mismatches"]:
        print(f"\nMismatches ({len(res['mismatches'])}):")
        for mm in res["mismatches"]:
            print(
                f"  {mm['application_id']} [{mm['primary_label']}]: "
                f"exp={mm['expected_flags']} pred={mm['predicted_flags']} -> {mm['cause']}"
            )
    else:
        print("\nMismatches: 0")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate deterministic verify node & demo zones.")
    parser.add_argument("--split", choices=["dev", "eval"], help="Evaluate verify node on dev or eval.")
    parser.add_argument("--freeze", action="store_true", help="Freeze verify parameters before eval.")
    parser.add_argument("--zones", action="store_true", help="Compute 100-applicant score zone distribution.")
    parser.add_argument("--name-threshold", type=float, default=0.85)
    parser.add_argument("--employer-threshold", type=float, default=0.85)
    parser.add_argument("--date", default=DEFAULT_APPLICATION_DATE)
    args = parser.parse_args(argv)

    params = load_policy_params(
        DEFAULT_POLICY_THRESHOLDS_PATH,
        name_similarity_threshold=args.name_threshold,
        employer_similarity_threshold=args.employer_threshold,
    )

    if args.freeze:
        h = freeze_verify_protocol(params=params, application_date=args.date)
        print(f"Verify protocol frozen -> {DEFAULT_VERIFY_PROTOCOL_MD_PATH} (hash={h})")

    if args.split == "dev":
        res = evaluate_verify_split("dev", params=params, application_date=args.date)
        DEFAULT_VERIFY_DEV_OUT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_VERIFY_DEV_OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
        _print_split_summary(res)
    elif args.split == "eval":
        try:
            res = run_verify_eval_with_guard(params=params, application_date=args.date)
        except VerifyProtocolError as exc:
            print(f"REFUSED: {exc}")
            return 1
        _print_split_summary(res)

    if args.zones:
        z = compute_demo_zone_distribution(params=params, application_date=args.date)
        print("\n=== 100-APPLICANT SCORE ZONE DISTRIBUTION ===")
        print(f"Counts: {z['zone_counts']}")
        print(f"Prob summary: {z['probability_summary']}")
        print("By primary label:")
        for lbl, c in z["zone_by_label"].items():
            print(f"  {lbl:18s}: {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
