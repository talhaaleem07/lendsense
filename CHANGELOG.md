# Changelog

All notable releases and milestone phases of **LendSense** are recorded here.

## [1.0.0] - 2026-12-25

### Added (Authentication, Privacy Controls & UI Overhaul)
- **Email Authentication & Password Policy (`003_email_auth.sql`):** Normalized email login (`POST /auth/login`, `/auth/me`, `/auth/change-password`, `/auth/password-policy`), configurable 8–12 character complexity policy with denylist, keyed HMAC-SHA256 email hashes in `audit_log`, and CLI management commands (`api.manage`).
- **Deployment Modes & Hardened Uploads (`004_document_limits.sql`):** Explicit `DEPLOYMENT_MODE=demo|production` with fail-closed LLM/PII acknowledgements, `GET /config`, PDF magic-byte/pypdf/encryption/active-content/text validation, SHA-256 deduplication, per-application storage quotas, and optional `ANTIVIRUS_COMMAND` scanner hook.
- **Privacy, Encryption & Access Controls (`005_privacy_controls.sql`):** AES-256-GCM at-rest document encryption with keyring rotation (`api/crypto.py`), configurable retention sweeper + `purge-expired` CLI + `DELETE` endpoints, `VISIBILITY_SCOPE=all|own_and_assigned` with `POST /applications/{id}/assign`, pre-LLM `redact_sensitive` PII masking, and `MIN_INPUT_COVERAGE` gating.
- **Staff Onboarding & Password Recovery (`006_staff_onboarding.sql`):** Pluggable `EmailSender` (`console` / `smtp` STARTTLS), `WEB_BASE_URL`-anchored single-use SHA-256 tokens (`user_tokens`), `/admin/users` CRUD with last-admin guards, and `/accept-invite` + `/reset-password` flows.
- **Fintech Back-Office UI & Theme System:** Redesigned Next.js App Router portal with Radix UI primitives, Light/Dark/System theme (`ThemeProvider` + `ThemeToggle`), mobile navigation drawer, 4-step application wizard, unbuffered document viewer streaming, two-column review & four-eyes decision flow, and tabbed `/admin` governance views.
- **Repository Cleanup:** Untracked root `.vitest-cache`, removed unused `@radix-ui/react-tabs`, stripped notebook outputs (`docs/notebooks/01_eda.ipynb`), consolidated progress logs into `docs/PROJECT_JOURNAL.md`, moved public docs to `docs/`, and condensed `README.md`.

## [0.x] - Phase Highlights
- **Phase 1 (Data & Baseline):** Deterministic 85/15 split (`261,384` train / `46,127` test), leak-free fold-internal preprocessing (`205` features), and Logistic Regression baseline (`0.7693` CV ROC-AUC).
- **Phase 2 (Model & Policy):** Optuna-tuned XGBoost (`0.7861` CV / `0.7897` held-out test ROC-AUC), Isotonic calibration (`0.0024` test ECE), 3-zone policy thresholds (`t_low=0.132`, `t_high=0.290`), and subgroup fairness audit.
- **Phase 3 (GenAI & Agent):** Synthetic salary-slip corpus (`100` digital + `25` adversarial PDFs), Gemini extraction (`100%` dev/eval), hybrid `pgvector` + TF-IDF policy RAG (`92.6%` Hit@5), and LangGraph workflow with four-eyes `human_approval` (`20/20` post-fix adversarial invariants).
- **Phase 4 (API, Web & Deployment):** FastAPI + Next.js BFF + Neon Postgres portal, `scrypt` + JWT cookie isolation, SHA-256 hash-chained `audit_log`, `/admin` latency/PSI drift monitoring, and Vercel/Render live deployment.
