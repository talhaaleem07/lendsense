# LendSense CV, LinkedIn & Portfolio Materials

*(All metrics sourced from [results_summary.json](../../../reports/results_summary.json) and [claims_ledger_final.md](../../../reports/claims_ledger_final.md).)*

---

## 1. One-Page ATS CV Entry (Three Lengths)

### Version A — 4 Bullets (Full-Stack AI / ML Engineer)
- **LendSense — Credit-Risk Underwriting Assistant** (`Python`, `XGBoost`, `LangGraph`, `FastAPI`, `Next.js`, `PostgreSQL`)
  - Trained and calibrated a leak-free credit default model on `261,384` Home Credit rows (`205` features across `5` tables, 5-fold CV `0.7861` ROC-AUC), achieving **`0.7897` ROC-AUC (`95% CI [0.7827, 0.7969]`)** and **`0.27563` expected cost/applicant** (vs. `0.31459` single cutoff) in a single locked evaluation on `46,127` held-out rows; audited subgroup fairness and proxy predictability (`0.8961` gender / `0.9620` `<30` age proxy AUC).
  - Built a human-in-the-loop **LangGraph** agent with **Gemini** structured salary-slip extraction (`100.00%` exact match on `100` synthetic digital PDFs) and hybrid **pgvector + TF-IDF Retrieval-Augmented Generation (RAG)** over `56` policy rules (`92.6%` Hit@5 `[76.6%, 97.9%]`, `88.9%` grounded gold citations on `27` synthetic in-scope questions), holding `20/20` safety invariants across `20` synthetic adversarial cases.
  - Engineered a **FastAPI** + **Next.js** Backend-for-Frontend (BFF) portal with `HttpOnly` cookie **JSON Web Token (JWT)** sessions, **Role-Based Access Control (RBAC)** (`officer`, `senior_officer`, `admin`), four-eyes review, gateway-key/rate-limit protection, and a SHA-256 hash-chained **PostgreSQL** `audit_log`.
  - Automated **Continuous Integration/Continuous Deployment (CI/CD)** (`6` GitHub Actions jobs: offline `pytest`, `pgvector` contract tests, `ruff`, `Next.js` lint/typecheck/Vitest/`axe-core`, hygiene, Docker) and deployed across **Vercel**, **Render**, and **Neon** with latency and Population Stability Index (PSI) drift monitoring.

### Version B — 3 Bullets (Balanced)
- **LendSense — Credit-Risk Underwriting Assistant**
  - Built a calibrated **XGBoost** + **Isotonic Regression** credit model on `307,511` Home Credit rows (`0.7897` `[0.7827, 0.7969]` held-out ROC-AUC on `46,127` locked rows, `38.59%` top-10% defaulter capture) with **TreeSHAP** explanations and a cost-based 3-zone policy.
  - Orchestrated a **LangGraph** underwriting agent with **Gemini** slip extraction (`100%` on `100` synthetic PDFs), hybrid **pgvector** **Retrieval-Augmented Generation (RAG)** (`92.6%` Hit@5 on `27` synthetic questions), and `20/20` adversarial safety invariants where the **Large Language Model (LLM)** never computes risk or approves loans.
  - Shipped a **FastAPI** + **Next.js** **Backend-for-Frontend (BFF)** app with **PostgreSQL** persistence, **JSON Web Token (JWT)** **Role-Based Access Control (RBAC)**, four-eyes approval, hash-chained audit logs, PSI drift monitoring, and 6-job **Continuous Integration (CI)**.

### Version C — 2 Bullets (Compact)
- **LendSense — Credit-Risk Underwriting Assistant**
  - Trained a calibrated **XGBoost** + **TreeSHAP** credit model (`0.7897` `[0.7827, 0.7969]` one-time held-out ROC-AUC on `46,127` rows) and **LangGraph** assistant (**Gemini** extraction on `100` synthetic slips, hybrid **pgvector RAG** `92.6%` Hit@5 on `27` synthetic questions, `20/20` adversarial invariants).
  - Built and deployed a **FastAPI** + **Next.js** BFF + **PostgreSQL** portal with **JSON Web Token (JWT)** **Role-Based Access Control (RBAC)**, four-eyes review, SHA-256 hash-chained audit logs, PSI drift monitoring, and **GitHub Actions** CI.

---

## 2. Skills Block

- **Legitimately Used in This Project:** `Python`, `TypeScript`, `XGBoost`, `scikit-learn`, `PyTorch` (tabular multilayer perceptron benchmark), `Optuna`, `SHAP` (native TreeSHAP), `MLflow`, `LangGraph`, `Google Gemini API`, `pgvector`, `FastAPI`, `Next.js` (App Router), `PostgreSQL`, `Docker`, `GitHub Actions`, `pytest`, `Vitest`, `Playwright`.
- **Do Not Claim:** `LightGBM`, `CatBoost`, `Kubernetes`, `microservices`, `fine-tuning` or `training LLMs`, `Kafka`, `Redis`, `Terraform`, `real production banking/KYC integrations`.

---

## 3. LinkedIn & GitHub Metadata

- **GitHub Repository Description (`<= 350` chars, currently `214` chars):**
  `Credit-risk underwriting prototype: calibrated XGBoost (0.7897 held-out ROC-AUC), TreeSHAP, LangGraph + Gemini slip extraction & pgvector policy RAG, FastAPI + Next.js BFF portal, RBAC, and hash-chained audit.`
- **GitHub Website URL:** `https://lendsense.vercel.app`
- **GitHub Suggested Topics (10):** `credit-risk`, `xgboost`, `langgraph`, `rag`, `pgvector`, `fastapi`, `nextjs`, `postgresql`, `machine-learning`, `ai-safety`
- **LinkedIn Project Title:** `LendSense — Human-in-the-Loop Credit-Risk Underwriting System`
- **LinkedIn Project Description (5 lines):**
  Built an end-to-end credit underwriting prototype combining calibrated XGBoost (`0.7897` `[0.7827, 0.7969]` held-out ROC-AUC on `46,127` locked Home Credit rows) with a LangGraph advisory assistant.
  Uses Gemini for structured extraction on `100` synthetic salary slips and hybrid pgvector + TF-IDF RAG over `56` fictional policy rules (`92.6%` Hit@5 on `27` synthetic questions).
  Enforces strict trust boundaries: risk probabilities come only from the frozen ML model, never the LLM, and `20/20` adversarial safety invariants held across prompt-injection tests.
  Deployed a Next.js BFF + FastAPI + Neon Postgres portal with `HttpOnly` JWT sessions, four-eyes senior-officer review, a SHA-256 hash-chained audit log, and PSI drift monitoring.
  Honest scope: portfolio prototype using synthetic documents and partial (`~13/205`) demo features; full model card and limitations in the repo.
- **LinkedIn Featured Blurb:** *"LendSense: Full-stack credit-risk ML + bounded GenAI underwriting assistant (XGBoost, LangGraph, pgvector RAG, FastAPI, Next.js BFF, Postgres). Live demo + 3-minute walkthrough."*

---

## 4. 4-Line Cover / Outreach Pitch

> I built **LendSense**, an end-to-end credit-risk underwriting system combining calibrated **XGBoost** (`0.7897` held-out ROC-AUC on `46,127` locked rows) with a **LangGraph** + **Gemini** + **pgvector RAG** assistant behind a **FastAPI** and **Next.js** portal.
> To keep GenAI safe in a regulated-style workflow, the LLM never computes risk scores or approves loans—it extracts synthetic documents and drafts memos while deterministic rules, four-eyes RBAC, and a SHA-256 hash-chained Postgres audit log enforce policy (`20/20` adversarial invariants).
> Every design choice, fairness/proxy audit (`0.8961` gender proxy AUC after dropping protected fields), and honest limitation is documented in the model card and backed by offline/DB/E2E CI suites.
> Live demo: https://lendsense.vercel.app | Repo: https://github.com/talhaaleem07/lendsense
