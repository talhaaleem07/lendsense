# Verify Node Pre-Registered Protocol (Day 17)

- **Frozen at:** `2026-12-17T06:51:19.090369+00:00`
- **Protocol SHA-256:** `1aa222455a09bfe0cb2dd50147bca61731966529406014aa2705f86d8e5ca1d3`
- **Application reference date:** `2026-12-17`
- **Rule R-4.2 interpretation (conservative):**
  - `months_old in 0..3` -> fresh (no flag)
  - `months_old > 3` and `<= 6` -> raise `stale_document` (`R-4.2`, severity `outside_3_month_window`)
  - `months_old > 6` -> raise `stale_document` (`R-4.2`, severity `stale_over_6_months`)
  - `months_old < 0` -> raise `stale_document` (`R-4.2`, severity `future_dated`)

## Frozen Thresholds & Parameters

| Parameter | Value | Governing Rule |
|---|---:|---|
| `name_similarity_threshold` | `0.85` | Code heuristic (dev-tuned) |
| `employer_similarity_threshold` | `0.85` | Code heuristic (dev-tuned) |
| `slip_fresh_max_months` | `3` | `R-4.2` |
| `slip_stale_over_months` | `6` | `R-4.2` |
| `income_tolerance_pct` | `10.0%` | `R-4.5` |
| `income_escalation_pct` | `25.0%` | `R-4.6` |
| `arithmetic_tolerance_pkr` | `PKR 1` | `R-4.7` |

## Evaluation Discipline

1. Similarity thresholds may only be inspected/adjusted on `--split dev` (60 slips).
2. Eval (`--split eval`, 40 slips) runs **once** after freeze; `agent/eval_verify.py` refuses eval before freeze, refuses a second eval run, and aborts if the computed `protocol_hash` differs from the frozen hash.
3. Metrics reported per split: per-flag precision, recall, F1, exact-set match, flag confusion counts, and an explicit explanation of every mismatch.
