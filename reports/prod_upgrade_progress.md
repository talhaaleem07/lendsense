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
- **P2b — PII Controls, Retention & Case Access Control**: **MISSING**
- **P3 — Invites, Password Reset & Admin User Management**: **MISSING**
- **P4–P6 — Web UI Overhaul, Admin Users & Screenshots**: **MISSING**

## Exact Next Step
Run P2b (pre-LLM PII redaction/masking, retention purge, and case-level access control).
