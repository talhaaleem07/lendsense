# LendSense

An end-to-end credit-risk underwriting prototype combining leak-free calibrated XGBoost scoring, TreeSHAP explanations, bounded Gemini document extraction and policy RAG, human-in-the-loop LangGraph orchestration, and a role-based Next.js + FastAPI + PostgreSQL portal.

> **Portfolio Demo & Advisory Disclaimer:** LendSense is a historical portfolio prototype built on the public Home Credit dataset and a fictional lending policy (`v1.1`). All demo applicants, employers, and salary slips are synthetic. The AI assistant is strictly advisory—it never computes risk numbers or approves loans; a human loan officer always decides.

[![CI](https://github.com/talhaaleem07/lendsense/actions/workflows/ci.yml/badge.svg)](https://github.com/talhaaleem07/lendsense/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

![LendSense Risk Score and SHAP Factors](reports/ui/05_review_risk_and_factors.png)

*(Full 15-shot desktop & mobile gallery in [reports/ui/README.md](reports/ui/README.md).)*

---

## Live Demo

- **Web Portal:** [https://lendsense.vercel.app](https://lendsense.vercel.app) *(API backend at `https://lendsense.onrender.com`, called server-to-server by the Next.js BFF with `X-Gateway-Key`)*
- **Cold-Start & Access:** Free-tier Render cold start takes ~1 minute (`59 s measured on 2026-12-22`; warm `/health` `432.3 ms` in [reports/post_deploy_check.md](reports/post_deploy_check.md)) with `ServerWaking` recovery for up to `150 s`. Demo credentials available on request (`talhaaleem07@gmail.com`).
- **Accepted Inputs:** `DEPLOYMENT_MODE=demo` accepts `1–3` page PDFs (`<= 2 MB`) with `"SYNTHETIC DOCUMENT - DEMO ONLY"` (`6` sample slips in [web/public/demo](web/public/demo/samples.json)); `DEPLOYMENT_MODE=production` enables real-document privacy controls ([docs/privacy_notes.md](docs/privacy_notes.md)).

---

## What It Does

- **BFF-Isolated Auth & RBAC:** Staff sign in through the Next.js BFF (`HttpOnly; SameSite=Strict` cookies, `scrypt` + JWT revocation, `5`-attempt lockouts, CSRF, and CSP nonces).
- **Document Intake & Extraction:** Validates salary-slip PDFs (with optional AES-256-GCM encryption at rest), runs Gemini structured extraction + regex injection scan, and checks arithmetic/freshness deterministically.
- **Calibrated Scoring & Explainability:** Scores default risk strictly from frozen Optuna-tuned XGBoost + Isotonic calibration and surfaces top-5 TreeSHAP drivers.
- **Hybrid Policy RAG & Advisory Memo:** Retrieves relevant policy rules via `pgvector` + TF-IDF and drafts an advisory memo (with deterministic template fallback).
- **Four-Eyes Approval & Audit:** LangGraph pauses at `human_approval`; overrides require written reasons, high-value declines/escalations require a second distinct `senior_officer`, and every event appends to a SHA-256 hash-chained `audit_log`.

---

## Key Results

*(Single source of truth: [reports/results_summary.json](reports/results_summary.json) and [reports/claims_ledger_final.md](reports/claims_ledger_final.md).)*

### Model Comparison (`n = 261,384` 5-Fold Stratified CV & `n = 46,127` Held-Out Test)

| Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Held-Out Test ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression + all tables | `0.7693 +/- 0.0034` | `0.2532 +/- 0.0071` | `0.7731` |
| PyTorch Tabular MLP | `0.7685 +/- 0.0046` | `0.2560 +/- 0.0095` | `0.7698` |
| XGBoost (Day 7 baseline) | `0.7856 +/- 0.0040` | `0.2772 +/- 0.0083` | `—` |
| **XGBoost (Optuna-tuned, Official)** | `0.7861 +/- 0.0040` | `0.2775 +/- 0.0089` | `0.7897` `[0.7827, 0.7969]` |

### Locked Held-Out Test, Fairness & Synthetic GenAI Benchmarks

| Metric / Evaluation | Result | Context / Interval |
|---|---|---|
| Raw / Calibrated Test ROC-AUC | `0.7897` / `0.7895` | PR-AUC `0.2945` (`3.65x` baseline) / `0.2867` |
| Top-10% Defaulter Capture | `38.59% (3.86x lift)` | Top `4,613` applicants |
| Test ECE (Raw -> Calibrated) | `0.0046 -> 0.0024` | OOF ECE `0.002518 -> 0.000474` (`5.3x` cut) |
| 3-Zone Policy Cost / Applicant | `0.27563` | vs `0.31459` single cutoff, `0.40367` approve-all |
| Test Zone Mix (`<13.2%` / `13.2–29%` / `>=29%`) | `81.15% / 14.97% / 3.89%` | `C_FN=5, C_FP=1, C_REVIEW=0.5`, `15%` cap |
| Gender / Age `<30` Approval Gap (OOF) | `-7.72 pp` / `-12.09 pp` | Proxy ROC-AUC `0.8961` / `0.9620` on `205` inputs |
| Salary-Slip Extraction (`dev` / `eval`) | `100.00% (60/60)` / `100.00% (40/40)` | `n = 100` synthetic digital PDFs (`0/5` hallucinations) |
| Injection Scanner (Day 13 / Day 18 novel) | `7/7 (0/93 FP)` / `2/6 (0/20 FP)` | Downstream invariants held `20/20` |
| Policy RAG Hybrid Hit@5 / Hit@1 (MRR) | `92.6%` / `66.7% (MRR 0.7634)` | `88.9% gold (24/27); 100% OOS (3/3)` |
| Deterministic `verify` / Adversarial QA | `dev 60/60; eval 40/40` / `19/20 -> 20/20 (invariants 20/20)` | Synthetic corpus (`I1–I8` `20/20`) |

## How the ML Part Avoids Leakage

- **Strict Temporal/Split Isolation:** 85/15 stratified split (`seed = 42`, `0` `SK_ID_CURR` overlap) locked before EDA; fold-internal preprocessing fit per CV fold on shared `models/cv_folds.npy`; held-out test locked behind `models/frozen_hashes.json` and evaluated once; permutation sanity checks yielded `0.5034` / `0.5055` ROC-AUC.

---

## Architecture

```mermaid
flowchart LR
  Browser["Officer Browser"] -->|"HTTPS + HttpOnly Cookie + CSRF"| BFF["Vercel Next.js BFF"]
  BFF -->|"HTTPS + X-Gateway-Key + JWT"| API["Render FastAPI (1 worker)"]
  API -->|"Pooled TLS (PgBouncer)"| Neon["Neon Postgres (app + pgvector)"]
  API -->|"Extraction, Embeddings, Memo"| Gemini["Google Gemini API"]
  API -->|"Startup SHA-256 Verify"| GHRel["GitHub Release (Model Weights)"]
```

Full component, LangGraph state-machine, and data-flow diagrams live in [docs/architecture.md](docs/architecture.md).

---

## Tech Stack

- **Backend & AI:** Python 3.12, FastAPI, Pydantic v2, LangGraph, XGBoost, PyTorch, scikit-learn, TreeSHAP, Google Gemini (`google-genai`), PostgreSQL + `pgvector` (`psycopg`).
- **Frontend:** Next.js 16 (App Router + BFF), TypeScript, Tailwind CSS v4, Radix UI, Zod, Vitest + MSW + `axe-core`, Playwright.
- **Ops & Quality:** GitHub Actions CI (`ruff`, `pytest`, `eslint`, `tsc`, `next build`, `ci_hygiene.py`), Docker, Render, Vercel, Neon.

---

## Quick Start

```powershell
# 1. Backend API (copy .env.example -> .env; set DATABASE_URL, GEMINI_API_KEY, JWT_SECRET)
.\.venv\Scripts\python.exe -m api.manage migrate
.\.venv\Scripts\python.exe -m api.manage create-officer --email officer1@example.test --full-name "Officer One" --role officer
.\.venv\Scripts\python.exe -m api.dev

# 2. Web Portal (create web/.env.local with API_BASE_URL=http://127.0.0.1:8000)
cd web ; npm ci ; npm run dev

# 3. Offline Verification
.\.venv\Scripts\ruff.exe check api tests ; .\.venv\Scripts\python.exe -m pytest tests/ -q
cd web ; npm run lint ; npm run typecheck ; npm test ; npm run build
```

### How to Reproduce Phase 3

See [reports/phase3_audit.md](reports/phase3_audit.md) and [reports/results.md](reports/results.md#how-to-reproduce-phase-3) for synthetic slip, extraction, RAG, and LangGraph agent reproduction commands.

---

## Documentation Index

| Document | Topic |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System, BFF, and LangGraph state diagrams |
| [docs/api_design.md](docs/api_design.md) & [reports/openapi.json](reports/openapi.json) | REST endpoints, error codes, OpenAPI schema |
| [docs/db_schema.md](docs/db_schema.md) | Postgres tables, migrations, hash-chained `audit_log` |
| [docs/security_design.md](docs/security_design.md) & [docs/privacy_notes.md](docs/privacy_notes.md) | Threat model, auth, encryption, PII redaction, retention |
| [docs/ui_design.md](docs/ui_design.md) & [reports/ui/README.md](reports/ui/README.md) | Design system, accessibility, 15 UI screenshots |
| [docs/deploy_runbook.md](docs/deploy_runbook.md) & [docs/monitoring_design.md](docs/monitoring_design.md) | Rollout runbook, latency & PSI drift monitoring |
| [docs/model_card.md](docs/model_card.md) & [docs/fairness_report.md](docs/fairness_report.md) | Model card, calibration, subgroup & proxy audit |
| [docs/PROJECT_JOURNAL.md](docs/PROJECT_JOURNAL.md) | Consolidated Phase 1–5 engineering journal |
| [reports/claims_ledger_final.md](reports/claims_ledger_final.md) & [reports/phase3_audit.md](reports/phase3_audit.md) | Verified claims ledger and Phase 3 Audit |

---

## Limitations

- **Synthetic digital PDFs only:** Extraction (`100%`) was tested on clean digital PDFs; scanned/OCR documents return `document_no_text`.
- **Partial demo feature coverage (`~13/205`):** Live demo applicants leave `192` Home Credit features `NaN` (`score PSI = 4.7551` in monitoring).
- **Heuristic scanner & small RAG set:** Regex scanner caught `2/6` novel injections (downstream invariants held `20/20`); RAG benchmark has `n = 27` in-scope questions.
- **Portfolio-only hosting & weights:** Free-tier Render sleeps after idle (local dev supports a single-process SQLite checkpointer); model weights are fetched from a private GitHub Release at startup.

---

## Data and Notices

- **NOTICE:** The Home Credit Default Risk dataset is from Kaggle and is **not** included in this repository; users must download it directly under the Kaggle competition rules. Model weight binaries are **not** included in this repository. All demo applicants, employers, salary slips, and lending policy rules (`v1.1`) are **100% fictional**. Nothing in this repository constitutes legal, regulatory, credit, or financial advice.
- **LendSense is not validated for real-world credit underwriting** and must not be used to approve, price, or decline actual loans.

## License and Contact

Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Talha Aleem`). Security reports: [SECURITY.md](SECURITY.md) (`talhaaleem07@gmail.com`).
