# LendSense

An end-to-end credit-risk underwriting prototype combining leak-free calibrated XGBoost scoring, TreeSHAP explanations, bounded Gemini document extraction and policy RAG, human-in-the-loop LangGraph orchestration, and a role-based Next.js + FastAPI + PostgreSQL portal.

> **Portfolio Demo & Advisory Disclaimer:** LendSense is a historical portfolio prototype built on the public Home Credit dataset and a fictional lending policy (`v1.1`). All demo applicants, employers, and salary slips are synthetic. The AI assistant is strictly advisory—it never computes risk numbers or approves loans; a human loan officer always decides.

[![CI](https://github.com/talhaaleem07/lendsense/actions/workflows/ci.yml/badge.svg)](https://github.com/talhaaleem07/lendsense/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Live Demo

- **Web Portal:** [https://lendsense.vercel.app](https://lendsense.vercel.app)
- **API Backend:** `https://lendsense.onrender.com` *(backend service called server-to-server by the Vercel Next.js BFF with `X-Gateway-Key`; not for direct browser use)*
- **Cold-Start Behavior:** After idle, the first request can take about a minute (59 s measured on 2026-12-22); warm `/health` verified at `432.3 ms` in [post_deploy_check.md](reports/post_deploy_check.md). The UI shows a `ServerWaking` recovery screen for up to `150 s`.
- **Demo Access:** Available on request (`talhaaleem07@gmail.com`). A video walkthrough and screenshots are below.
- **What the Demo Accepts:** `DEPLOYMENT_MODE=demo` (legacy `DEMO_MODE=true`) accepts only `1–3` page PDFs (`<= 2 MB`) containing `"SYNTHETIC DOCUMENT - DEMO ONLY"`, including the `6` fictional sample applicants and slips in [web/public/demo](web/public/demo/samples.json), subject to a daily scoring quota (`DAILY_SCORE_LIMIT=100`). For real-document deployments (`DEPLOYMENT_MODE=production`), see [privacy_notes.md](reports/privacy_notes.md).

---

## Screenshots

| Application Queue | Risk Score & Top-5 SHAP Factors |
|---|---|
| ![Application List](reports/ui/02_list.png) | ![Risk and Factors](reports/ui/05_review_risk_and_factors.png) |

| Four-Eyes Second Review | Hash-Chained Audit Timeline |
|---|---|
| ![Second Review](reports/ui/10_second_review.png) | ![Audit Timeline](reports/ui/11_audit_timeline.png) |

*(Full 15-shot desktop & mobile gallery in [reports/ui/README.md](reports/ui/README.md).)*

---

## What It Does (Officer Workflow)

1. **Sign In:** Officer or senior officer authenticates via the Next.js BFF (`HttpOnly; SameSite=Strict` cookie; browser never sees the JWT).
2. **Create Application:** Enter applicant profile and `10` numeric inputs (or load one of `6` pre-filled fictional samples).
3. **Upload Synthetic Salary Slip:** Upload a `1–3` page PDF (`<= 2 MB`) stored as Postgres `bytea` and validated against `DEMO_MODE` rules.
4. **Run Asynchronous Assistant (`?wait=false` -> `202`):** LangGraph extracts slip fields (Gemini), runs deterministic checks, scores risk with frozen XGBoost + Isotonic, computes TreeSHAP drivers, retrieves policy rules via hybrid pgvector + TF-IDF RAG, and drafts an advisory memo.
5. **Review & Decide:** Officer inspects the calibrated probability, verification table, clickable policy citations, and memo, then submits `approve`, `decline`, `request_documents`, or `escalate` (overrides require a written reason).
6. **Four-Eyes & Audit:** High-value declines (`> PKR 1,500,000`), escalations, and quarantined injection cases require a **different** `senior_officer` for second review; every event is appended to a SHA-256 hash-chained `audit_log`.

---

## Architecture

```mermaid
flowchart LR
  Browser["Officer Browser"] -->|"HTTPS + HttpOnly Cookie + CSRF"| BFF["Vercel Next.js BFF (sin1)"]
  BFF -->|"HTTPS + X-Gateway-Key + X-Client-IP + JWT"| API["Render FastAPI (singapore, 1 worker)"]
  API -->|"Pooled TLS (PgBouncer)"| NeonApp["Neon Postgres (app schema)"]
  API -->|"Pooled TLS (pgvector HNSW)"| NeonRules["Neon Postgres (public.policy_rules)"]
  API -->|"Structured Extraction, Embeddings, Memo"| Gemini["Google Gemini API"]
  API -->|"Startup Fetch + SHA-256 Verify"| GHRel["Private GitHub Release (Model Weights)"]
```

```mermaid
flowchart TD
  Start(["__start__"]) --> Extract["extract (Gemini JSON + Regex Scanner)"]
  Extract --> Verify["verify (Deterministic Rules)"]
  Verify -->|"Missing/Unusable"| CannotProcess["cannot_process"]
  Verify -->|"Valid Slip"| Score["score (Frozen XGBoost + Isotonic)"]
  Score --> Explain["explain (TreeSHAP Top-5 Factors)"]
  Explain --> Policy["policy (Hybrid RAG + Deterministic Rules)"]
  Policy --> Memo["memo (LLM Draft or Template Fallback)"]
  CannotProcess --> Memo
  Memo --> HumanApproval["human_approval (Postgres Interrupt)"]
  HumanApproval -->|"Needs Four-Eyes"| SecondReview["second_review (Different Senior Officer)"]
  HumanApproval -->|"Single Officer Complete"| Finalize["finalize (Audit Log)"]
  SecondReview --> Finalize
  Finalize --> End(["__end__"])
```

The browser communicates exclusively with the Vercel Next.js BFF, which holds the JWT in an `HttpOnly` cookie and forwards allow-listed requests with `X-Gateway-Key` and sanitized `X-Client-IP` to the single-worker Render FastAPI service. Render fetches frozen model artifacts from a private GitHub Release at startup, verifies their SHA-256 digests against [artifacts/manifest.json](artifacts/manifest.json), persists state in Neon Postgres, and invokes Gemini only for bounded extraction, embeddings, and draft memos. Full diagrams are in [reports/architecture.md](reports/architecture.md).

---

## Key Results

*(Single source of truth: [reports/results_summary.json](reports/results_summary.json) and [reports/claims_ledger_final.md](reports/claims_ledger_final.md).)*

### Model Comparison (5-Fold Stratified CV `n = 261,384` & Held-Out Test `n = 46,127`)

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Held-Out Test ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression + all tables | `0.7693 +/- 0.0034` | `0.2532 +/- 0.0071` | `0.7731` |
| PyTorch Tabular MLP | `0.7685 +/- 0.0046` | `0.2560 +/- 0.0095` | `0.7698` |
| XGBoost (Day 7 baseline) | `0.7856 +/- 0.0040` | `0.2772 +/- 0.0083` | `—` |
| **XGBoost (Optuna-tuned, Official)** | `0.7861 +/- 0.0040` | `0.2775 +/- 0.0089` | `0.7897` `[0.7827, 0.7969]` |

### Locked Held-Out Test & Cost-Based Policy (`n = 46,127`, Evaluated Once)

| Metric | Value | 95% Bootstrap CI / Context |
|---|---|---|
| Raw Test ROC-AUC / PR-AUC | `0.7897` / `0.2945` | `[0.7827, 0.7969]` / `[0.2815, 0.3083]` (`3.65x` baseline) |
| Calibrated Test ROC-AUC / PR-AUC | `0.7895` / `0.2867` | `[0.7824, 0.7966]` / `[0.2742, 0.3002]` |
| Top-10% Defaulter Capture | `38.59% (3.86x lift)` | Top `4,613` applicants |
| Test ECE (Equal-Width, Raw -> Cal) | `0.0046 -> 0.0024` | OOF ECE `0.002518 -> 0.000474` (`5.3x` cut) |
| 3-Zone Policy Cost / Applicant | `0.27563` | `[0.26973, 0.28167]` (vs `0.31459` single cutoff, `0.40367` approve-all) |
| Test Zone Mix (`<13.2%` / `13.2–29%` / `>=29%`) | `81.15% / 14.97% / 3.89%` | Under `C_FN=5, C_FP=1, C_REVIEW=0.5`, `15%` cap, idealized review |

### Fairness Headline (Train OOF `n = 261,384`)

| Subgroup / Proxy Check | Value | Interval / Note |
|---|---|---|
| Gender Approval Gap (`M` vs `F`) | `-7.72 pp` | `DIR 0.908 [0.904, 0.911]` (base default `10.13%` vs `7.00%`) |
| Age `<30` Approval Gap (vs `30-39`) | `-12.09 pp` | `DIR 0.843 [0.837, 0.850]` |
| Proxy Predictability (`CODE_GENDER` / `Age <30`) | `0.8961` / `0.9620` | 3-fold OOF ROC-AUC using only the `205` non-sensitive inputs |

### Synthetic GenAI & Adversarial QA Evaluations

| Evaluation (Strictly Synthetic Corpus) | Result | Sample Size / Interval |
|---|---|---|
| Salary-Slip Extraction (`dev` / locked `eval`) | `100.00% (60/60)` / `100.00% (40/40)` | `n = 100` digital PDFs (`0/5` hallucinations) |
| Regex Injection Scanner (Day 13 / Day 18 novel) | `7/7 (0/93 FP)` / `2/6 (0/20 FP)` | Heuristic layer; downstream invariants held `20/20` |
| Policy RAG Hybrid Hit@5 / Hit@1 (MRR) | `92.6%` / `66.7% (MRR 0.7634)` | `n = 27` in-scope (`[76.6%, 97.9%]` / `[47.8%, 81.4%]`) |
| Policy RAG Gold Citations / OOS Abstention | `88.9% gold (24/27); 100% OOS (3/3)` | `n = 30` questions (`[71.9%, 96.2%]` Wilson CI) |
| Deterministic `verify` Node Exact Match | `dev 60/60; eval 40/40` | `n = 100` synthetic slips |
| Adversarial QA (`first_run` -> `post_fix`) | `19/20 -> 20/20 (invariants 20/20)` | `n = 20` synthetic adversarial cases (`I1–I8` `20/20`) |

---

## How the ML Part Avoids Leakage

- **Split Before EDA:** Deterministic 85/15 stratified split (`seed = 42`) ran before any exploratory plots or statistics (`0` `SK_ID_CURR` overlap).
- **Fold-Internal Preprocessing:** Imputation, winsorization (`[0.1%, 99.9%]`), scaling, rare-level grouping, and entity encoding are fit strictly inside each CV fold.
- **Shared Folds:** Logistic Regression, XGBoost, Optuna tuning, and PyTorch MLP all use identical `models/cv_folds.npy` splits.
- **Single-Use Held-Out Test:** `data/features_test.parquet` was locked behind SHA-256 hashes (`models/frozen_hashes.json`) and `.test_evaluated`, evaluated once on Day 11.
- **Permutation Sanity Test:** Shuffled-target Fold-0 checks yielded `0.5034` (Phase 1) and `0.5055` (Phase 2) ROC-AUC, confirming zero target leakage.

---

## How the GenAI Part Stays Safe

- **Documents Are Untrusted Data:** Uploaded PDFs are checked for `%PDF` magic bytes, `1–3` pages, `<= 2 MB`, and `DEMO_MODE` marker; `PROMPT_V1` treats slip text strictly as untrusted input.
- **Risk Numbers Never Come From the LLM:** Only the frozen XGBoost + Isotonic model computes default probabilities (`score_node`).
- **Advisory Memo Only:** Gemini drafts a memo (or falls back to a deterministic template); it cannot set flags or recommend approvals.
- **Deterministic Checks & Policy:** Arithmetic, freshness, name/employer similarity, DBR, and four-eyes rules are deterministic Python code.
- **Human Approval & Four-Eyes:** LangGraph interrupts at `human_approval`; overrides require reasons and high-risk/escalated cases require a second distinct `senior_officer`.
- **Tamper-Evident Audit:** Every state transition and agent event appends to a SHA-256 hash-chained `audit_log` protected by an append-only Postgres trigger.

---

## Fairness and Limits

OOF subgroup analysis ([reports/fairness_report.md](reports/fairness_report.md)) shows auto-approval gaps (`-7.72 pp` for `M` vs `F`; `28.24 pp` across age bands) that follow historical default-rate differences while keeping within-group calibration error low (`ECE_ew` `0.0026–0.0088`). Excluding sensitive columns (`CODE_GENDER`, `DAYS_BIRTH`, etc.) removes direct usage, but proxy models still recover gender (`0.8961` AUC) and age `<30` (`0.9620` AUC) from correlated inputs. This audit measures trade-offs on historical data; it does **not** prove regulatory compliance or causal fairness.

---

## Security and Operations

- **Auth & BFF Isolation:** `hashlib.scrypt` passwords, HS256 JWTs (`30 min` TTL) stored solely in an `HttpOnly; SameSite=Strict` cookie by the Next.js BFF, DB-persisted token revocation and `5`-attempt account lockouts, custom-header + `Origin` CSRF checks, and per-request CSP nonces.
- **Gateway & Rate Limits:** Render API rejects requests without `X-Gateway-Key` (`403 gateway_required`); BFF forwards sanitized `X-Client-IP` so visitors get independent sliding-window rate-limit buckets, plus `DAILY_SCORE_LIMIT=100` (`daily_usage`).
- **Monitoring & Drift:** `GET /admin/metrics` exposes a `2,000`-request per-process latency ring buffer; `GET /admin/drift` tracks PSI (`R-11.1`) against `261,384` training rows (demo traffic shows `score PSI = 4.7551` `alert` because demo applicants supply only `~13/205` features).
- **Production Privacy Controls:** Supports `DEPLOYMENT_MODE=demo|production` with AES-256-GCM document encryption at rest, configurable retention purging (`DOCUMENT_RETENTION_DAYS`), case-level `VISIBILITY_SCOPE`, pre-LLM PII redaction (`redact_sensitive`), and `MIN_INPUT_COVERAGE` gating ([reports/privacy_notes.md](reports/privacy_notes.md)).
- **Staff Onboarding & Recovery:** Admin-only staff invitations (`/admin/users`), single-use SHA-256 tokens via pluggable `EmailSender` (`console` or stdlib STARTTLS `smtp`), `WEB_BASE_URL`-anchored links, and enumeration-safe password resets ([reports/security_design.md](reports/security_design.md)).

---

## Quality Gates

- **CI (`.github/workflows/ci.yml`):** `python-api` (Ruff + offline API/agent/RAG/extract tests + coverage), `python-ml` (CPU torch + synthetic ML tests), `db-tests` (`pgvector/pgvector:pg16` contract + migrations), `web` (ESLint, TypeScript, Vitest + MSW + `axe-core`, `next build`), `hygiene` (`ci_hygiene.py`), and `docker` build + `/health` check.
- **Test Counts & Coverage:** Day 23 matrix ([reports/test_matrix.md](reports/test_matrix.md)) tracks `198` Python + `33` Web tests (expanded in Day 24–25); offline `api/ + agent/` statement coverage is `63.24%` ([reports/coverage_summary.md](reports/coverage_summary.md) — informational, as `PostgresRepository` and live CLI scripts require `RUN_DB_TESTS=1` / live runs).

---

## Run It Locally

### 1. Create Officers & Run the API (`python -m api.dev`)

```powershell
# Copy .env.example to .env and set DATABASE_URL, GEMINI_API_KEY, JWT_SECRET (>=32 chars)
.\.venv\Scripts\python.exe -m api.manage migrate
.\.venv\Scripts\python.exe -m api.manage create-officer --email officer1@example.test --full-name "Officer One" --role officer
.\.venv\Scripts\python.exe -m api.dev   # single worker on 127.0.0.1:8000
```

### 2. Run the Web Portal (`web/`)

```powershell
cd web
# Create web/.env.local with API_BASE_URL=http://127.0.0.1:8000 (and API_GATEWAY_KEY if enabled)
npm ci
npm run dev
```

### 3. Run Automated Tests

```powershell
.\.venv\Scripts\ruff.exe check api tests
.\.venv\Scripts\python.exe -m pytest tests/ -q
cd web ; npm run lint ; npm run typecheck ; npm test ; npm run build
```

### 4. Reproduce ML Pipeline (Requires Kaggle Data)

Download the Home Credit Default Risk CSVs into `data/raw/` (several hours on CPU/GPU):

```powershell
python -m src.data
python -m src.build_features
python -m src.baseline
python -m src.xgb_cv
python -m src.tune_xgb
python -m src.mlp_cv
python -m src.calibration
python -m src.policy
python -m src.final_model
python -m src.final_eval --freeze
python -m src.final_eval --evaluate-test-once
python -m src.fairness
```

### How to Reproduce Phase 3

See [reports/phase3_audit.md](reports/phase3_audit.md) and [reports/results.md](reports/results.md#how-to-reproduce-phase-3) for the Phase 3 synthetic slip, extraction, RAG, and LangGraph agent reproduction commands.

---

## Repository Map

| Path | Contents |
|---|---|
| `src/` | ML cleaning, features, CV/tuning, calibration, policy, SHAP, fairness, GenAI extract/RAG, `make_results_summary.py` |
| `agent/` | LangGraph underwriting graph (`state`, `params`, `nodes`, `memo`, `graph`, `inference`) |
| `api/` | FastAPI service, Postgres/InMemory/SQLite repositories, auth, RBAC, rate limits, monitoring, migrations |
| `web/` | Next.js 16 App Router BFF + officer/admin UI, Vitest + MSW + `axe-core` tests, Playwright E2E |
| `policy/` | Fictional lending policy `v1.1` (`lending_policy.md`, PDF) and frozen RAG eval questions |
| `demo/` | `100` synthetic salary slips, `demo/applications.json`, `20` adversarial QA cases |
| `artifacts/` | Committed `manifest.json` & `README.md` (weights fetched at runtime from private release) |
| `reports/` | Model card, architecture diagrams, audits, claims ledgers, `results_summary.{json,md}`, [progress_log.md](reports/progress_log.md) |
| `tests/` | Offline network-guarded pytest suites and Postgres contract tests |

---

## Limitations

1. **Synthetic documents only:** Extraction (`100%`) was tested on clean digital PDFs; scanned/OCR or mobile photos remain untested.
2. **Partial demo inputs (`~13/205`):** Live demo scores leave `192` Home Credit features `NaN` and demonstrate pipeline wiring rather than real borrower risk.
3. **Heuristic injection scanner (`2/6` novel recall):** Regex scanning is defense-in-depth only; safety relies on schema isolation and human review.
4. **Small RAG benchmark (`n = 27` in-scope):** Wide Wilson CIs (`[76.6%, 97.9%]` Hit@5) and weak multi-rule full-gold citation (`20.0%`, `1/5`).
5. **Policy `v1.1` ambiguities:** `4` documented edge cases remain open in [reports/phase3_audit.md](reports/phase3_audit.md).
6. **Free-tier hosting:** Render sleeps after ~15 min idle, rate limits/latency ring buffers are per-process, local dev can use a single-process SQLite checkpointer (`CHECKPOINT_BACKEND=sqlite`, whereas production uses Postgres), and Docker images are built in CI rather than locally.
7. **Private weights:** Model weights are omitted from git and fetched from a private GitHub Release at startup.

---

## Data and Notices

- **NOTICE:** The Home Credit Default Risk dataset is from Kaggle and is **not** included in this repository; users must download it directly under the Kaggle competition rules. Model weight binaries are **not** included in this repository. All demo applicants, employers, salary slips, and lending policy rules (`v1.1`) are **100% fictional**. Nothing in this repository constitutes legal, regulatory, credit, or financial advice.
- **Full Progress Log (Days 1–24):** Moved verbatim to [reports/progress_log.md](reports/progress_log.md) (including the Phase 1–3 gate audits; see [reports/phase3_audit.md](reports/phase3_audit.md) for the **Phase 3 Audit**).
- **LendSense is not validated for real-world credit underwriting** and must not be used to approve, price, or decline actual loans.

---

## License and Contact

Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Talha Aleem`). Security reports: [SECURITY.md](SECURITY.md) (`talhaaleem07@gmail.com`).
