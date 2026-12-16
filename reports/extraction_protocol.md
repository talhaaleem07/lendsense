# Day 14 Extraction Evaluation Protocol (Frozen)

- **Frozen Timestamp (UTC):** `2026-12-16T21:56:37.269476+00:00`
- **Prompt Version:** `PROMPT_V1`
- **Prompt + Schema SHA-256:** `b03c63f01ce99a566b00a7b5eb790f58089630483ac1d5a6aec86d9d91d1896f`
- **Schema Version:** `v1`
- **Model Name:** `gemini-3.5-flash-lite`
- **Client Rate Limit (`--rpm`):** `8.0`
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
