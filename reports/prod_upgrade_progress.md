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
- **P3 — Invites, Password Reset & Admin User Management**: **DONE** (`test_p3_onboarding_recovery.py`: 5 passed with `RUN_DB_TESTS=1` on Neon temp schema; `p3-onboarding.test.tsx`: 3 passed with `axe-core`; full offline suite verified)
  - Pluggable `EmailSender` (`api/email.py`: `ConsoleEmailSender` masking tokens in production + `SmtpEmailSender` stdlib STARTTLS); links built strictly from `WEB_BASE_URL`
  - `api/migrations/006_staff_onboarding.sql` (additive: `officers.status`, `invited_at`, `last_login_at`, `user_tokens`)
  - 32-byte urlsafe SHA-256 single-use tokens (`72h` invite, `60m` reset), constant-time hash compare, session revocation on reset
  - Admin endpoints (`/admin/users`, `resend-invite`, `deactivate`, `reactivate`, `role`) with last-admin & self-deactivation guards
  - Public token endpoints (`/auth/accept-invite`, `/auth/forgot-password` enumeration-safe + IP/email rate limits, `/auth/reset-password`)
  - Web UI: `/admin/users`, `/accept-invite`, `/reset-password`, `LoginView` `"Forgot password?"`, BFF allow-list & `proxy.ts`
- **P4 — Design System, App Shell & Sign-in**: **DONE** (48 web vitest passed across 13 files; `eslint .` 0 errors; `tsc --noEmit` 0 errors; `next build` succeeded; `npm audit` 0 vulnerabilities; Edge screenshots in `reports/ui_redesign/`)
  - Allowed packages pinned (`@radix-ui/react-dialog`, `@radix-ui/react-dropdown-menu`, `@radix-ui/react-tabs`, `@radix-ui/react-popover`, `@radix-ui/react-tooltip`, `@radix-ui/react-visually-hidden`, `class-variance-authority`, `tailwind-merge`)
  - Design brief (`reports/ui_redesign_brief.md`), component catalogue (`reports/ui_components.md`), CSS tokens (light + `prefers-color-scheme: dark`), `Inter` via `next/font/google`
  - `AppShell` mobile drawer (`<768px` Radix Dialog), user menu (`DropdownMenu`), `/config` `Demo`/`Production` badge, restyled `error.tsx` & `not-found.tsx`
  - Split `/login` layout, `PasswordInput` Caps Lock hint, shared `PasswordPolicyChecklist` + strength meter on `/account/password`, `/accept-invite`, `/reset-password`
- **P5 — Applications List, New-Application Wizard & Document/Assistant**: **DONE** (`232 passed, 7 skipped` offline pytest incl. 3 in `test_p5_list_and_file.py`; `52 passed` web Vitest across 14 files incl. `p5-views.test.tsx`; `eslint .` 0 errors; `tsc --noEmit` 0 errors; `next build` succeeded; `npm audit` 0 vulnerabilities; real-stack Edge screenshots in `reports/ui_redesign/p5-*.png`)
  - Backend: `GET /applications` server-side `q`, `zone`, `sort` (`updated` | `amount`) across all repositories (`api/repository.py`, `api/main.py`); `GET /applications/{id}/documents/{version}/file` streaming PDF endpoint (`application/pdf`, `inline`, `nosniff`, `CSP: sandbox`, `no-store`, `document_viewed` audit, AES-256-GCM decryption, `VISIBILITY_SCOPE` + `403` for admin); OpenAPI & `api-types.generated.ts` regenerated
  - BFF: `fetchUpstreamStream` (`web/src/lib/api-server.ts`) and `isBinaryStream` pass-through in `web/src/app/api/bff/[...path]/route.ts` + `web/src/lib/bff-security.ts`
  - Web: Overhauled `ApplicationsListView.tsx` (`My queue`, `q`/`status`/`zone`/`sort`, pagination, `ResponsiveTable`, `Tooltip` PKT timestamps, scoring auto-refresh), `NewApplicationView.tsx` (4-step `Stepper` wizard, per-step `zod` validation, PKR formatting, memory-only `beforeunload`, `/config`-gated sample loader, `n of 205` coverage badge, `submittingRef` double-submit guard), and `ApplicationDetailView.tsx` (sticky header + 5-stage `Stepper`, `"What happens next"` + `KeyValue` Summary cards, `/config` upload requirements, progress bar, full P2a error mapping, `"Open document"` streaming links, 5-step Assistant progress panel)
- **P6 — Review, Decision/Four-Eyes, Audit & Admin Overhaul**: **PARTIAL (offline code, tests, build complete; live Neon E2E screenshots partially blocked by network)**
  - `ReviewTabPanel.tsx` & `DecisionPanel.tsx`: Sticky summary header, section anchor nav, desktop 2-column layout + mobile sticky bottom bar opening `DecisionPanel` in Radix `Dialog` sheet, refined SVG risk bar (`13.2%`/`29.0%`), gated `"Not enough inputs to assess"` state, quarantine fixed sentence only, TreeSHAP tooltips, collapsible policy accordions, four-eyes `Stepper`, confirmation `Dialog`, `Toast` with `audit_id`, double-submit `submittingRef` guard
  - `AuditTabPanel.tsx`: Category filter pills (`All`/`Documents`/`Assistant`/`Decisions`/`Security`), event icons, PKT + relative time `Tooltip`, whitelisted payload `<details>`
  - `AdminAuditView.tsx` & `AdminMonitoringPanel.tsx`: Tabbed `/admin` (`Overview`, lazy `Monitoring` with inline SVG latency/PSI bars, `Users`, read-only `Settings` from `/config`)
  - Tests: `web/src/test/p6-views.test.tsx` + all 15 Vitest files passing; `web/e2e/p6-redesign-shots.spec.ts` & `e1..e4` updated; 4/9 P6 screenshots captured (`p6-review-desktop.png`, `p6-decision-card.png`, `p6-review-mobile.png`, `p6-audit-timeline.png`); remaining 5 screenshots + E1–E4 live-stack run pending Neon network connectivity

- **P7 — Integration, CI, Post-Deploy & Rollout Runbook**: **DONE (offline gates, CI, post-deploy, summary & runbook complete; live Neon `RUN_DB_TESTS=1` and E2E pending Neon connectivity)**
  - Added `tests/test_p7_mode_integration.py` (demo 6 sample flows + production end-to-end without marker)
  - Updated `scripts/post_deploy_check.py` (`CHECK_EMAIL`, `/api/bff/config` check, `CHECK_MODE=demo|production`, strict `403 gateway_required`) + `tests/test_day24_deploy_and_monitoring.py`
  - Updated `.github/workflows/ci.yml` with P1–P7 offline & DB test suites (YAML validated)
  - Added `web/e2e/p7-upgrade-flows.spec.ts` and updated `reports/e2e_report.md`
  - Created `reports/production_upgrade_summary.md` and appended ordered stepwise live rollout + production checklist to `reports/deploy_runbook.md`

## Exact Next Step
Run `RUN_DB_TESTS=1` and `npm --prefix web run e2e` when Neon Postgres is reachable, then proceed to P8 (final wrap-up / README / screenshots).
