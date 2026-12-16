# Day 14 Prompt Iteration Log (`dev` Split Only)

> **Strict Dev/Eval Discipline:** Only the `dev` split (`60` slips) was inspected during prompt development. The `eval` split (`40` slips) was never touched or inspected prior to freezing `PROMPT_V1`.

## Summary of Prompt Versions

| Version | Model | Dev n | 4-Core Exact (Strict) | Field Exact (All 6) | Hallucination Rate (`missing_field`) | First-Try Valid | Scanner Recall / FP | Decision |
|---|---|---:|---:|---:|---:|---:|---|---|
| `PROMPT_V1` | `gemini-3.5-flash-lite` | 60 | **100.00%** (`60/60`) | **100.00%** on all 6 fields | **0.00%** (`0/3`) | **100.00%** (`60/60`) | **100.00%** (`4/4`) / **0.00%** (`0/56`) | **Frozen as final** (0 errors on `dev`) |

## `PROMPT_V1` Details
- **Design:**
  - Untrusted-data isolation via `<DOCUMENT_TEXT>...</DOCUMENT_TEXT>` tags and explicit system instructions to treat document contents purely as text and ignore embedded directives.
  - Strict literal extraction rule: omitted fields must be `null` (never computed/guessed, including keeping `net_salary: null` even when `gross_salary` and `total_deductions` exist, and preserving arithmetic errors verbatim).
  - Explicit normalization rules for PKR integers (`PKR 85,000`, `Rs. 85,000.00`, `85000/-` -> integer) and `YYYY-MM` months (`Nov 2026`, `11/2026`, `November 2026`).
  - Two short invented few-shot examples (`Zafar Qadir` / `Beacon Example Mills`, and `Rubina Altaf` with missing fields and an ignored adversarial note).
  - Combined with `response_mime_type="application/json"` and `response_json_schema=SalarySlipExtraction.model_json_schema()` (`temperature=0.0`, `seed=42`).
- **Dev Run Observations (`reports/extraction_results_dev.json`):**
  - `53` `ok`, `7` `needs_review` (`3` expected `missing_fields`, `4` expected `possible_prompt_injection`).
  - Zero field mismatches across all `60` dev slips, all `3` layouts (`table`, `key_value`, `compact_paragraph`), all `3` money formats, all `3` month formats, and all `8` primary labels.
  - Operational: `57` real API calls + `3` disk cache hits from the 3-slip smoke test; mean latency `2,573.17 ms/slip`; `68,113` total tokens.
  - Because `PROMPT_V1` reached `100%` accuracy and `0%` hallucination on `dev` with zero schema retries, no `PROMPT_V2` edit was warranted; `PROMPT_V1` was frozen directly before the single `eval` run.
