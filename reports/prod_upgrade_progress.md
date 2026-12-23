# LendSense Production Upgrade Progress

Last updated: 2026-12-23

## Checklist
- **P0 — Read-Only Investigation & Upgrade Map**: **DONE** ([production_upgrade_map.md](file:///d:/lendsense/reports/production_upgrade_map.md))
- **P1 — Email Auth & Configurable Password Policy**: **DONE** (pending final verification run)
  - `api/migrations/003_email_auth.sql` (additive: `email`, `full_name`, `must_change_password`, `password_changed_at`, nullable `username`, partial unique index on `lower(email)`)
  - `api/config.py`, `api/security.py`, `api/audit.py`, `api/repository.py`, `api/deps.py`, `api/schemas.py`, `api/main.py`, `api/manage.py`
  - `reports/openapi.json` & `web/src/lib/api-types.generated.ts` regenerated (`username` removed)
  - `web/src/lib/password-policy.ts`, `/account/password`, `LoginView.tsx`, `AppShell.tsx`, BFF `/api/auth/login` & `/api/auth/change-password`
  - `scripts/post_deploy_check.py`, `web/scripts/e2e_stack.py`, `web/e2e/helpers.ts`, `api/smoke.py`
  - Docs: `reports/security_design.md`, `reports/api_design.md`, `reports/db_schema.md`, `reports/deploy_runbook.md`, `README.md`, `.env.example`, `render.yaml`
- **P2a / P2b — Document Modes & PII Controls**: **MISSING**
- **P3 — Invites, Password Reset & Admin User Management**: **MISSING**
- **P4–P6 — Web UI Overhaul, Admin Users & Screenshots**: **MISSING**

## Exact Next Step
Run P2a/P2b (configurable document modes, `register_allowed_slip_dir` fix when `DEMO_MODE=false`, pre-LLM PII redaction, retention/access-control hardening).
