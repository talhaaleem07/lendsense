# LendSense Engineering Journal (Phases 1–5)

Consolidated development log across all five build phases. Frozen evaluation protocols, ledgers, and machine-readable summaries remain in `../reports/`.

---

## Phase 1: Data Split, Leak-Free Features & Baseline

- **Goal:** Establish a leak-free modeling foundation on the Home Credit Default Risk dataset (`307,511` rows).
- **Built:** Deterministic 85/15 stratified train/test split (`261,384` train / `46,127` test, `seed=42`, `0` `SK_ID_CURR` overlap) in [day3_split_summary.md](../reports/day3_split_summary.md), exploratory notebook ([01_eda.ipynb](notebooks/01_eda.ipynb)), and fold-internal preprocessing + baseline Logistic Regression (`0.7693` CV ROC-AUC, `0.2532` CV PR-AUC).
- **Key Decisions & Findings:** Split before EDA; excluded sensitive columns (`CODE_GENDER`, `DAYS_BIRTH`, etc.); verified zero target leakage via Fold-0 permutation test (`0.5034` ROC-AUC).

---

## Phase 2: Tuned XGBoost, Calibration, Fairness & Policy Thresholds

- **Goal:** Train, tune, calibrate, and lock the final tabular credit-risk model and cost-based decision policy.
- **Built:** 5-fold Stratified CV comparing Logistic Regression, PyTorch MLP (`0.7685` CV ROC-AUC), baseline XGBoost (`0.7856`), and Optuna-tuned XGBoost (`0.7861` CV ROC-AUC / `0.2775` PR-AUC); Isotonic calibration cutting OOF ECE `5.3x` (`0.002518 -> 0.000474`); 3-zone policy thresholds (`t_low=0.132`, `t_high=0.290`).
- **Key Results & Findings:** Single-use held-out test (`n=46,127`) achieved `0.7897` raw ROC-AUC (`0.7895` calibrated) and `0.27563` 3-zone policy cost; subgroup audit ([fairness_report.md](fairness_report.md)) measured `-7.72 pp` gender and `-12.09 pp` age `<30` approval gaps and high proxy predictability (`0.8961` / `0.9620` AUC).

---

## Phase 3: Synthetic Salary-Slip Extraction, Policy RAG & LangGraph Agent

- **Goal:** Build a bounded, human-in-the-loop GenAI underwriting assistant around the frozen credit model.
- **Built:** Synthetic corpus (`100` digital PDFs + `25` adversarial slips in `demo/`), Gemini structured extraction (`PROMPT_V1`), deterministic verification (`verify`), TreeSHAP explainer, hybrid pgvector + TF-IDF policy RAG (`public.policy_rules`), and LangGraph workflow with Postgres `human_approval` interrupt and four-eyes `second_review`.
- **Key Results & Findings:** `100.00%` exact extraction (`60/60` dev, `40/40` eval; `0/5` hallucinations), `92.6%` RAG Hit@5 (`88.9%` gold citations, `100%` OOS abstention), and `20/20` post-fix adversarial invariants (`I1–I8`) in [claims_ledger_phase3.md](../reports/claims_ledger_phase3.md).

---

## Phase 4: FastAPI Backend, Next.js BFF Portal & Hardening

- **Goal:** Expose the underwriting workflow through an authenticated, deployable web portal and API.
- **Built:** FastAPI service (`api/`), Postgres/InMemory/SQLite repositories, `hashlib.scrypt` auth, HS256 JWTs in `HttpOnly; SameSite=Strict` BFF cookies (`web/`), `X-Gateway-Key` & `X-Client-IP` isolation, SHA-256 hash-chained `audit_log`, `/admin` monitoring & drift PSI (`R-11.1`), and CI workflows.
- **Key Decisions & Findings:** Deployed to Vercel (`web/`) + Render (`api/`) + Neon Postgres with startup artifact SHA-256 verification against `artifacts/manifest.json` and `59 s` free-tier cold-start recovery (`ServerWaking`).

---

## Phase 5: Authentication, Privacy Controls & UI Overhaul

- **Goal:** Prepare LendSense for real-document capability, staff onboarding, and polished light/dark UX.
- **Built:** Email-based auth + configurable password policy (`003_email_auth.sql`), `DEPLOYMENT_MODE=demo|production` with fail-closed LLM/PII acknowledgements ([privacy_notes.md](privacy_notes.md)), AES-256-GCM at-rest encryption + retention + `VISIBILITY_SCOPE` + pre-LLM PII redaction (`004`–`005`), staff invite/reset onboarding (`006`), redesigned officer/admin UI ([ui_design.md](ui_design.md)), and user-controllable Light/Dark/System theme.
- **Reference:** Upgrade architecture map archived at [production_upgrade_map.md](archive/production_upgrade_map.md) and summary in [production_upgrade_summary.md](production_upgrade_summary.md).
