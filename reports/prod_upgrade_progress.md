# LendSense Production Upgrade Progress

Last updated: 2026-12-23

## Checklist
- **P0 — Read-Only Investigation & Upgrade Map**: **DONE** ([production_upgrade_map.md](file:///d:/lendsense/reports/production_upgrade_map.md))
- **P1 — Email Auth & Configurable Password Policy**: **DONE** (212 passed, 4 skipped offline; 38 web vitest passed)
- **P2a — Deployment Modes & Hardened Upload Validation**: **DONE** (pending final verification run)
  - `DEPLOYMENT_MODE=demo|production` with legacy `DEMO_MODE` alias and fail-closed `PRODUCTION_ACK_LLM_DATA` + `PRODUCTION_ACK_PII`
  - `upload_dir` registered in both modes; `mlruns/` blocked
  - Hardened PDF checks (`document_encrypted`, `document_active_content`, `document_no_text`, `document_too_many_pages`, `document_quota_exceeded`, `document_scan_rejected`), SHA-256 dedupe, `DocumentScanner` (`ANTIVIRUS_COMMAND`)
  - `api/migrations/004_document_limits.sql` (additive: relaxes 2MB/3-page CHECK constraints on `documents`)
  - `GET /config` + `GET /api/bff/config` + web UI mode-aware Banner, NewApplicationView, ApplicationDetailView
  - Docs: `reports/privacy_notes.md`, `reports/security_design.md`, `reports/api_design.md`, `reports/deploy_runbook.md`, `README.md`, `.env.example`, `render.yaml`
- **P2b — PII Controls, Retention & Case Access Control**: **DONE** (225 passed, 6 skipped offline; `RUN_DB_TESTS=1` P2a+P2b temp-schema Postgres tests passed; 60/60 DEV-split `redact_sensitive` regression matched all 4 core fields with 0 mismatches; 42 web vitest passed; `cryptography==50.0.2` pinned)
  - AES-256-GCM encryption at rest (`api/crypto.py`, `DOCUMENT_ENCRYPTION_KEY` + keyring rotation, fail-closed in production)
  - `DOCUMENT_RETENTION_DAYS` startup/daily sweeper + `python -m api.manage purge-expired` + `DELETE /applications/{id}/documents/{version}` & `DELETE /applications/{id}` (`senior_officer` only, audit reason required)
  - `VISIBILITY_SCOPE=all|own_and_assigned` (`404` out-of-scope, `admin` sees none, `POST /applications/{id}/assign`)
  - Pre-LLM `redact_sensitive` (`src/extract.py`) + disabled production LLM disk cache + log/audit/drift hygiene
  - Coverage gate `MIN_INPUT_COVERAGE` (`insufficient_inputs`, `manual_review`, `insufficient_model_inputs`, web coverage chip + gated panel)
  - `api/migrations/005_privacy_controls.sql` (additive; tested on SQLite/InMemory; Postgres temp-schema test gated by `RUN_DB_TESTS=1`)
- **P3 — Invites, Password Reset & Admin User Management**: **MISSING**
- **P4–P6 — Web UI Overhaul, Admin Users & Screenshots**: **MISSING**

## Exact Next Step
Run P3 (invites, password reset, and admin user management).
