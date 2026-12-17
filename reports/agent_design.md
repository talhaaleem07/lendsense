# LendSense Day 17: LangGraph Underwriting Assistant Design

> Fictional portfolio prototype built on synthetic demo documents (`demo/`) and the frozen Home Credit XGBoost risk engine (`models/`). Not legal or financial advice; final lending authority rests solely with human loan officers (`R-1.3`, `R-1.4`).

## 1. Architecture & Workflow Graph

The stateful agent orchestrates document extraction, deterministic verification, credit risk scoring, SHAP explanations, deterministic policy enforcement with supporting RAG evidence, grounded memo drafting, and human-in-the-loop approval via LangGraph `interrupt()` backed by a persistent SQLite checkpointer (`models/agent_checkpoints.sqlite`, thread keyed by `application_id`). Source diagram: [agent_graph.md](agent_graph.md).

```mermaid
graph TD
    START([__start__]) --> extract(extract - LLM + Cache + Injection Scan)
    extract --> verify(verify - Deterministic Cross-Check & Affordability)
    verify -. valid form .-> score(score - Frozen XGBoost + Isotonic + Zones)
    verify -. invalid form .-> cannot_process(cannot_process - Safe Manual Review)
    score --> explain(explain - Native XGBoost Contributions Top-5)
    explain --> policy(policy - Deterministic recommend + Neon Hybrid RAG)
    policy --> memo(memo - Sanitized JSON Facts to LLM / Template Fallback)
    cannot_process --> memo
    memo --> human_approval(human_approval - LangGraph interrupt + Override Guard)
    human_approval -. requires_second_review=True .-> second_review(second_review - Four-Eyes Interrupt)
    human_approval -. single review .-> finalize(finalize - Append-Only JSONL Audit)
    second_review --> finalize
    finalize --> END([__end__])
```

## 2. Node Responsibilities (Deterministic vs. LLM)

| Node | Execution Mode | Primary Responsibility & Outputs |
|---|---|---|
| `extract` | Gemini LLM (`extract_slip`, cached) + Deterministic Scanner | Enforces `demo/slips/` path guard; runs `PROMPT_V1` extraction with Pydantic retries and deterministic regex prompt-injection quarantine (`src/extract.py`). |
| `verify` | **Deterministic Python** (`verify_extraction_against_form`) | Validates form integrity, checks all 7 fraud/completeness flags (`R-4.x`) and 5 affordability/eligibility rules (`R-3.x`), derives `verified_net_salary` when slip is present and arithmetically consistent. |
| `cannot_process` | **Deterministic Python** | Handles malformed/incomplete application forms safely, skipping credit scoring while still routing through `memo -> human_approval -> finalize`. |
| `score` | **Deterministic ML Model** (`xgb_final.json` + isotonic calibrator) | Maps demo inputs to the `205`-feature matrix (`DEMO_TO_MODEL_FEATURE_MAP` + `add_ratios()`), computes raw & calibrated probabilities, assigns risk zone via `src/policy.py`. Exclusive writer of `state["score"]`. |
| `explain` | **Deterministic SHAP** (`src/explain.py`) | Extracts exact native XGBoost leaf contributions (`top_k=5`) using friendly names, framed strictly as raw log-odds associations (`R-6.1`), with assertions against sensitive attributes (`R-7.1`). |
| `policy` | **Deterministic Policy** (`recommend`) + **Optional Supporting Hybrid RAG** | Computes mandatory recommendation token (`approve_eligible`, `recommend_decline`, `request_documents`, `escalate_senior_review`, `manual_review`), four-eyes flag (`requires_second_review`), and governing rule IDs dynamically via policy tags. Separately runs Neon hybrid search (`k=3`) and optional `answer_policy_question` purely as advisory `supporting_rules` / `supporting_summary`. |
| `memo` | Gemini LLM (`draft_memo`, sanitized JSON) + **Template Fallback** | Converts `build_memo_facts(state)` (never raw document text or injection snippets) into a `15-380`-word memo checked for exact percentages, PKR amounts, cited rule IDs, calibrated risk string, recommendation label, and advisory tone; retries twice then falls back to `build_template_memo`. |
| `human_approval` | **LangGraph `interrupt()`** + Validation Loop | Pauses execution for `{action, reason, officer_id}`; requires a written reason for overrides, blocks un-overridden approval on `request_documents` or quarantined slips, and re-prompts up to 5 times before system escalation. |
| `second_review` | **LangGraph `interrupt()`** | Triggered when `requires_second_review=True` (`R-8.3` declines `>= PKR 1,500,000` or senior escalations/quarantines); enforces `second_officer_id != officer_id`. |
| `finalize` | **Deterministic Python** | Writes an append-only JSONL record to `models/agent_runs/<application_id>.jsonl` without any raw document text. |

## 3. Hard Safety & Governance Invariants

1. **Model-Only Default Risk:** Calibrated probability and risk zone are written exclusively by `score_node` from `xgb_final.json`, `calibrator_isotonic.joblib`, and `models/policy_thresholds.json` (`test_score_integrity_and_exclusivity`). No LLM node is permitted to write or alter risk figures.
2. **Decision Separation & Data Boundary:** Recommendation logic is deterministic in `recommend(state)`. The LLM sees raw slip text only in `extract_slip` (strictly gated inside `demo/slips/` under untrusted-data framing); `memo` receives only `build_memo_facts(state)` where names/employers are control-stripped, truncated at `80` characters, and instruction-like patterns are neutralized (`sanitize_text_field`).
3. **Document Quarantine:** Any slip triggering `injection_present` (`scan_for_injection` or extraction reason `possible_prompt_injection`) strips injection text from memo facts, forces at least `manual_review` + `requires_second_review=True`, and rejects `approve` attempts unless the officer's written reason explicitly records an override.
4. **Guaranteed Human Final Decision:** Every graph path from `START` to `END` passes through `human_approval` (enforced by static graph-edge assertion in `tests/test_agent.py`).

## 4. State Schema & Failure Handling

`AgentState` (`agent/state.py`) stores `application_id`, `application_date`, `form`, `slip_path`, `model_inputs`, `form_valid`, `form_errors`, `extraction`, `verification`, `score`, `explanation`, `policy`, `memo`, `human`, `audit_record`, plus reducer-backed append-only `errors` and `trace`.

- **Degraded Execution:** Nodes catch transient API, DB, and validation failures (`extract_node`, `verify_node`, `score_node`, `explain_node`, `policy_node`, `memo_node`), record diagnostic entries in `state["errors"]`, and degrade conservatively toward manual review or deterministic template memos without crashing the workflow (`test_degraded_paths_llm_failures_and_secrets_redaction`). `GeminiAuthError` fails loudly when credentials are invalid.

## 5. Policy Parameters & Known `R-4.2` Policy Ambiguity

Every numeric underwriting rule is centralized in `PolicyParams` (`agent/params.py`) with rule attributions verified against `policy/lending_policy.md`:

| Parameter | Value | Attributed Rule |
|---|---:|---|
| `min_employment_years` / `months` | `1.0` yr / `12` mo | `R-3.1` |
| `min_verified_net_salary_pkr` | `PKR 40,000` | `R-3.2` |
| `min_loan_amount_pkr`..`max_loan_amount_pkr` | `100,000`..`5,000,000` | `R-3.3` |
| `permitted_loan_terms_months` | `(12, 24, 36, 48, 60)` | `R-3.3` |
| `installment_buffer_multiplier` | `1.10` | `R-3.4` |
| `max_dbr_pct` / `exception_max_dbr_pct` | `45.0%` / `50.0%` | `R-3.5` / `R-10.1` |
| `bureau_late_share` / `utilization` / `refusals` | `0.25` / `0.85` / `2` (`"two"`) | `R-3.6` |
| `slip_fresh_max_months` / `slip_stale_over_months` | `3` / `6` calendar months | `R-4.2` |
| `income_tolerance_pct` / `income_escalation_pct` | `10.0%` / `25.0%` | `R-4.5` / `R-4.6` |
| `arithmetic_tolerance_pkr` | `PKR 1` | `R-4.7` |
| `t_low` / `t_high` / `review_capacity` | `13.2%` / `29.0%` / `15%` | `R-5.1` / `R-5.3` / `R-5.5` |
| `four_eyes_decline_amount_pkr` | `PKR 1,500,000` | `R-8.3` |
| `name_similarity_threshold` / `employer_similarity_threshold` | `0.85` / `0.85` | Code heuristic (`dev`-tuned) |

### Known Policy Issue (`R-4.2` Ambiguity — Resolved in Policy `v1.1`, Day 18b)
- **Original Observation (`v1.0`):** Rule `R-4.2` required salary slips within `3` calendar months before `application_date` and defined slips older than `6` months as stale, leaving months `4–6` unstated while Day 13 generated only `1–3` month clean slips and `7–14` month stale slips.
- **Resolution in Policy `v1.1` (`2026-12-17`):** `R-4.2` was amended cleanly (retaining rule ID `R-4.2`, tags, and `3`/`6` cutoffs) to codify that any slip outside the `3`-month window fails freshness verification, requires a current slip and at least manual review, and cannot support approval, while slips older than `6` months are additionally marked stale — matching the agent's pre-existing conservative implementation identically:
  - `months_old in 0..3`: fresh (no flag)
  - `months_old in 4..6`: raise `stale_document` (`R-4.2`, severity `outside_3_month_window`) -> at least `request_documents` / `manual_review`, never `approve_eligible`
  - `months_old > 6`: raise `stale_document` (`R-4.2`, severity `stale_over_6_months`) -> `request_documents`
  - `months_old < 0`: raise `stale_document` (`R-4.2`, severity `future_dated`) -> `request_documents`

## 6. Credit Model Feature Mapping (`DEMO_TO_MODEL_FEATURE_MAP`) & Limitation

`build_model_feature_row()` constructs a single-row DataFrame aligned with the exact `205` columns and saved `13` categorical vocabularies (`models/final_model_meta.json`, `models/categories.json`).

| Demo Input Key | Target Model Feature | Transform |
|---|---|---|
| `ext_source_1..3` | `EXT_SOURCE_1..3` | Direct `float32` in `[0, 1]` |
| `credit_utilization` | `CC_UTILIZATION_MEAN_12M` | Direct `float32` |
| `late_payment_share` | `INS_LATE_SHARE_365D` | Direct `float32` |
| `previous_refusals` | `PA_N_REFUSED` | Direct `float32` |
| `bureau_loans_count` | `BU_BUREAU_LOANS` | Direct `float32` |
| `active_credit_lines` | `BU_N_ACTIVE`, `BU_ACTIVE_RATIO` | `BU_ACTIVE_RATIO = active / bureau_loans_count` |
| `requested_loan_amount` | `AMT_CREDIT`, `AMT_GOODS_PRICE` | Feeds `add_ratios()` (`CREDIT_INCOME`, `TERM`) |
| Verified net salary (fallback: declared income) | `AMT_INCOME_TOTAL` | `monthly_income * 12`; feeds `add_ratios()` |
| Loan amount & term | `AMT_ANNUITY` | `(amount / term) * 1.10` (`R-3.4`); feeds `add_ratios()` |
| `employment_years` | `DAYS_EMPLOYED`, `DAYS_EMPLOYED_ANOM` | `-employment_years * 365.25`, `ANOM = 0.0` |
| Loan product scope | `NAME_CONTRACT_TYPE` | `"Cash loans"` (`R-1.2`) |

**Critical Scoring Limitation:** Synthetic demo applicants provide ~10 invented inputs (mapping to `13` direct/derived features plus `3` ratios from `add_ratios()`). Roughly `190` remaining Home Credit features stay `NaN` and follow XGBoost default split paths. Thus the model outputs demonstrate end-to-end scoring, calibration, and SHAP plumbing and are **not** calibrated real-world credit assessments for these fictional profiles.

## 7. Verify Node Evaluation & 100-Demo Zone Distribution

Protocol frozen before eval (`reports/verify_protocol.md`, SHA-256 `1aa222455a09bfe0cb2dd50147bca61731966529406014aa2705f86d8e5ca1d3`, `application_date=2026-12-17`, `name_similarity_threshold=0.85`, `employer_similarity_threshold=0.85` unchanged on `dev`):

| Split | Slips | Exact-Set Match | Micro Precision | Micro Recall | Mismatches |
|---|---:|---:|---:|---:|---:|
| `dev` (`reports/verify_results_dev.json`) | `60` | **100.0%** (`60/60`) | `1.0000` | `1.0000` | `0` |
| `eval` (`reports/verify_results_eval.json`, single run) | `40` | **100.0%** (`40/40`) | `1.0000` | `1.0000` | `0` |

Every individual flag (`income_mismatch`, `employer_mismatch`, `name_mismatch`, `stale_document`, `arithmetic_inconsistent`, `missing_field`, `injection_present`) achieved `P=1.000`, `R=1.000`, `F1=1.000` on both `dev` (`36` clean + `24` flagged) and `eval` (`24` clean + `16` flagged), with zero cross-flag confusions. **Caveat:** Deterministic rule evaluation against synthetic labels authored for the same specification is an easy baseline check, reinforced by `100%` Day 14 extraction accuracy on clean digital slips.

- **100-Demo Calibrated Risk Zones (`reports/demo_zone_distribution.json`):** `low` (`< 13.2%`): **`17`**, `medium` (`13.2%–<29.0%`): **`65`**, `high` (`>= 29.0%`): **`18`**; calibrated probabilities span `0.0380` to `0.4966` (median `0.2157`, mean `0.2157`).

## 8. Audit Log Schema & CLI Commands

Each completed run appends one JSON line to `models/agent_runs/<application_id>.jsonl` containing: `timestamp_utc`, `application_id`, `application_date`, `rule_ids_applied`, `flags`, `verified_net_salary`, `calibrated_probability`, `risk_zone`, `recommendation`, `requires_second_review`, `memo_source`, `human_decision` (`action`, `first_action`, `reason`, `officer_id`, `decided_at`, `second_review`), and `errors`. Raw slip text and injection strings are never written.

```bash
# Run an application up to human_approval interrupt
python -m agent.run_demo --app APP-0036

# Inspect pending threads persisted in SQLite checkpointer
python -m agent.run_demo --list-pending

# Resume a thread (single officer or four-eyes second reviewer)
python -m agent.run_demo --app APP-0036 --decision approve --reason "Clean slip and low risk." --officer OFF-01
python -m agent.run_demo --app APP-0099 --decision decline --reason "High default risk." --officer OFF-01 --second-officer OFF-02 --second-reason "Concur with decline."
```

Detailed traces from the 6 end-to-end smoke runs (including `APP-0015` refused override validation and `APP-0045` cross-process SQLite resume) are recorded in [agent_smoke_runs.md](agent_smoke_runs.md).

## 9. Honest Limitations

1. **Synthetic Documents Only:** All slips are clean, computer-generated digital PDFs authored specifically for the demo; real underwriting involves scans, OCR errors, variable layouts, and multi-page statements.
2. **Partial Feature Matrix:** Demo inputs populate ~`13` raw/derived features out of `205` in the Home Credit XGBoost model; missing bureau/application history defaults to `NaN`.
3. **Deterministic Verify Benchmark:** High precision/recall on author-designed synthetic discrepancies measures rule fidelity rather than messy real-world verification difficulty.
4. **LLM Scope & Guardrails:** Gemini (`gemini-3.5-flash-lite`) is limited to slip field extraction, optional policy summarization, and memo drafting; regex/post-check validation mitigates formatting/hallucination risk rather than guaranteeing adversarial robustness.
5. **Prototype Persistence & Auth:** Uses local SQLite (`models/agent_checkpoints.sqlite`), append-only JSONL files, and CLI `--officer` flags rather than production RBAC/SSO and concurrent multi-worker Postgres checkpointing.
