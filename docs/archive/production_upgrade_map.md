# LendSense Production Upgrade Map (Read-Only Investigation)

Date: 2026-12-23 | Scope: Read-only audit of current codebase for (a) configurable/non-synthetic document mode, (b) email login + strict password policy, (c) UI overhaul.

---

## 1. Synthetic Restriction Map

### References Across the Repo
| Area | File & Lines | What It Does |
|---|---|---|
| Config | `api/config.py:304` | Parses `DEMO_MODE` env var (default `True`). |
| Startup | `api/deps.py:236-240` | **Only** when `settings.demo_mode` is true, calls `register_allowed_slip_dir(settings.upload_dir)` and `sweep_stale_temp_pdfs(settings.upload_dir)`. |
| API Errors | `api/errors.py:168` | Defines `DemoDocumentRejectedError` (`422`, code `demo_document_rejected`). |
| API Upload | `api/main.py:116,134-135,216-221` | Defines `DEMO_MARKER = "SYNTHETIC DOCUMENT - DEMO ONLY"`, documents demo-only upload in `OPENAPI_DESCRIPTION`, and in `_validate_pdf_bytes` rejects PDFs missing `DEMO_MARKER` when `settings.demo_mode` is true. |
| CLI | `api/manage.py:90-91,275` | `purge-demo-data` refuses to run unless `DEMO_MODE=true`. |
| Smoke | `api/smoke.py:240` | Sets `"DEMO_MODE": "true"` in smoke-test env. |
| Extraction | `src/extract.py:24-30,266-305` | Initializes `ALLOWED_SLIP_DIRS = (DEMO_SLIPS_DIR, DEMO_ADVERSARIAL_SLIPS_DIR)`; `register_allowed_slip_dir` appends `UPLOAD_DIR` (blocking repo root, `data/`, `models/`); `validate_slip_path` rejects any PDF outside `ALLOWED_SLIP_DIRS`. |
| Generators | `src/make_slips.py:35`, `src/make_adversarial.py:23` | Embeds `FOOTER_TEXT = "SYNTHETIC DOCUMENT - DEMO ONLY"` in synthetic slips. |
| Eval / Audit | `agent/eval_agent.py:167,416`, `src/audit_phase3.py:1103` | Checks that outputs/memos do not leak `SYNTHETIC DOCUMENT - DEMO ONLY` or `PK00DEMO...`. |
| Web UI | `web/src/components/ui/Banner.tsx:2-13`, `web/src/lib/constants.ts:6-7`, `web/src/app/layout.tsx:28` | Renders global top `Banner`: `"Portfolio demo. Fictional applicants and documents only..."`. |
| Web UI | `web/src/components/NewApplicationView.tsx:41,66,284,297-307,473` | Fetches `/demo/samples.json`, shows "Fictional Demo Presets" card and "Model inputs (demo)". |
| Web UI | `web/src/components/ApplicationDetailView.tsx:144,205,329,337-339,681-682,742,756` | Hardcodes `"Salary Slip Upload (Demo Mode)"`, `"Must include SYNTHETIC DOCUMENT - DEMO ONLY"`, `demo_document_rejected` error copy, and `"Demo marker verified"` badge. |
| Web UI | `web/src/components/ApplicationsListView.tsx:91,229-230`, `ReviewTabPanel.tsx:276,456-457`, `AdminAuditView.tsx:446`, `ServerWaking.tsx:70`, `format.ts:152` | Demo-specific empty states, waking-server copy, 205-feature caveat, and `"Synthetic salary slip uploaded"`. |
| Web BFF | `web/src/lib/bff-security.ts:34`, `web/src/lib/schemas.ts:228,289,578` | Allowlists `demo_document_rejected` error code; schemas include `demo_mode`, `demo_marker_verified`, `demo_caveat`. |
| Web Demo Assets | `web/public/demo/samples.json`, `web/public/demo/slips/slip_{006,011,015,024,036,040}.pdf` | 6 fictional sample JSON presets and PDFs served statically. |
| Deploy / Env | `Dockerfile:25`, `render.yaml:16-17`, `.env.example:17`, `.github/workflows/ci.yml:158`, `web/scripts/e2e_stack.py:12,176` | All default `DEMO_MODE=true`. |
| Tests & Docs | `tests/test_api.py:242,298,504,536,548,935-996`, `tests/test_security_day20.py:60`, `tests/test_repository_contract.py:164,242,438`, `tests/test_day24_deploy_and_monitoring.py:358`, `tests/test_extract.py:178`, `tests/test_agent.py:596`, `web/e2e/e3-documents-missing.spec.ts:29`, `web/src/test/form-and-upload.test.tsx:196,232,282`, `README.md:18,40,137`, `reports/api_design.md:33,70-76`, `reports/security_design.md:21,86`, `reports/ui_design.md:105` | Test and document `demo_document_rejected` and `DEMO_MODE=true`. |

### What Happens Today If `DEMO_MODE=false`?
Tracing a real-document upload (`POST /applications/{id}/documents` -> `POST /applications/{id}/score`):
1. **Startup (`api/deps.py:236-240`)**: `if settings.demo_mode:` is **skipped**. `register_allowed_slip_dir(settings.upload_dir)` is **not called**, and `sweep_stale_temp_pdfs` is **skipped**.
2. **Upload validation (`api/main.py:179-236`)**: `_validate_pdf_bytes` still enforces `<= MAX_UPLOAD_BYTES` (2 MB), PDF MIME/magic bytes `%PDF-`, `pypdf` parseability, and **`1 <= page_count <= 3`** (line 211). Line 218 skips the `DEMO_MARKER` check, so a real 1–3 page PDF is accepted with `demo_marker_verified=False`.
3. **Storage (`api/main.py:1359`, `api/migrations/001_init.sql:61-74`)**: Raw PDF bytes are stored in Postgres `documents.content` (`BYTEA`).
4. **Scoring & Temp File (`api/main.py:714`, `api/storage.py:12-21`)**: `_invoke_graph_score` calls `temp_slip_file(doc.content, settings.upload_dir)`, writing `UPLOAD_DIR/<uuid>.pdf` and passing `slip_path` to `svc.graph.invoke(...)`.
5. **Extraction Path Guard (`agent/nodes.py:801` -> `src/extract.py:329` -> `289-296`)**: `extract_slip` calls `validate_slip_path(path)`. Because `settings.upload_dir` was never registered in `ALLOWED_SLIP_DIRS`, `validate_slip_path` raises **`ValueError: Refusing path outside allowed demo slips directory`**.
6. **Graph Failure (`agent/nodes.py:840-860`)**: `extract_node` catches `Exception`, sets `extraction={"status": "needs_review", "reason": "extract_error", "extraction": None}`, and appends `errors=["extract_node_error: ValueError: ..."]`. Scoring completes with **no extracted salary** (falls back to declared income, flags missing/unreadable slip), or if `allow_non_demo` was expected, **all real PDF extraction silently breaks**!
7. **Other breakages**: `api/manage.py:91` refuses `purge-demo-data`; UI still displays `"Demo Mode"` and `"Must include SYNTHETIC DOCUMENT - DEMO ONLY"` (`ApplicationDetailView.tsx:681,742`).

---

## 2. Document Data Flow

1. **Upload & Validation (`api/main.py:162-236,1350-1359`)**: Stream-bounded read (`MAX_UPLOAD_BYTES = 2 MB`), MIME + `%PDF-` magic-byte check, `pypdf.PdfReader(io.BytesIO(raw_bytes))` page count (`1..3`) and text extraction.
2. **Storage (`api/migrations/001_init.sql:61-74`)**: Stored unencrypted in Postgres `{SCHEMA}.documents.content` (`BYTEA`), with `filename_sanitized`, `size_bytes`, `sha256`, `page_count`, `demo_marker_verified`, `uploaded_by`. Versioning is append-only `(application_id, version)`; old versions are **retained indefinitely** (no retention/TTL purge).
3. **Temp Materialization (`api/storage.py:12-21`, `api/main.py:714`)**: During scoring, `temp_slip_file` writes `doc.content` to `UPLOAD_DIR/<uuid>.pdf` and unlinks it in `finally:`. Stale files on crash are swept at startup only if `demo_mode=True` (`api/deps.py:238`).
4. **PDF Parsing & LLM Call (`src/extract.py:308-352`, `src/llm.py:242+`)**: `extract_pdf_text` extracts **all selectable text from all pages** via `pypdf`. After `scan_for_injection(slip_text)`, the **entire raw `slip_text`** is interpolated into `PROMPT_V1` (`<DOCUMENT_TEXT>{slip_text}</DOCUMENT_TEXT>`) and sent to **Google Gemini** (`GeminiClient.generate`). `DiskLLMCache` (`models/llm_cache/`) caches full responses on local disk if enabled.
5. **Memo Generation (`agent/memo.py:60-100`)**: `build_memo_facts` sanitizes `full_name` and `employer_name` (cap 80 chars, strips control chars/injection phrases) and sends `UNDERWRITING_FACTS` JSON (applicant name, employer, loan amount, term, calibrated risk, rule IDs) to Gemini.
6. **PII Fields**:
   - **Document text**: employee name, employer name, CNIC/national ID, bank account/IBAN, address, salary/deductions, designation.
   - **DB `applications` / `score_results`**: `full_name`, `employer_name`, `designation`, `declared_monthly_income`, `client_reference`, `verified_net_salary`, `memo` (contains applicant/employer names).
7. **Audit Log (`api/audit.py:16-35,65-83`, `api/main.py:1360-1374,831-851`)**: `FORBIDDEN_AUDIT_KEYS` blocks `raw_text`, `raw_slip_text`, `content`, `password`, `token`, etc. `document_uploaded` logs `{document_id, version, sha256, size_bytes, page_count}`. `score_run` logs `{score_id, document_version, model_sha256, policy_version, calibrated_probability, zone, flags, recommendation, requires_second_review, duration_ms, node_timings}`. No raw slip text or applicant name is in `audit_log`.
8. **Drift Observations (`api/migrations/002_monitoring.sql:10-19`, `api/main.py:810-829`)**: Stores `calibrated_probability`, `zone`, and numeric `inputs` (`model_inputs` + loan/income/tenure ratios). No names or document text.
9. **Third-Party Egress**:
   - **Google Gemini**: Full raw `slip_text` (extraction) + sanitized `UNDERWRITING_FACTS` (memo) + policy queries (RAG).
   - **Neon Postgres**: All applicant PII, `documents.content` (`bytea`), `score_results`, `decisions`, `audit_log`.
   - **Render (API)**: Structured JSON request logs (`api/errors.py:68-107` — method, path, status, `request_id`, no request bodies), ephemeral `/tmp/uploads/<uuid>.pdf`.
   - **Vercel (Web BFF)**: Next.js server logs (`console.error` on upstream anomalies only, e.g. `login/route.ts:80`), no PII logged intentionally.

---

## 3. Username / Login Map & Password Policy

### Identifier (`username`) Touchpoints
- **DB & Migrations**: `api/migrations/001_init.sql:5,15-16` (`officers.username TEXT NOT NULL`, unique index `idx_{SCHEMA}_officers_username_lower`).
- **Repository**: `api/repository.py:79,219-236,402-425` (`OfficerRecord.username`, `get_officer_by_username`, `deactivate_officer`, `update_officer_password`, `record_failed_login`, plus SQLite/Postgres implementations).
- **Security & Deps**: `api/security.py:123,262` (`AuthenticatedOfficer.username`); `api/deps.py:574`.
- **Schemas / OpenAPI**: `api/schemas.py:104-110` (`LoginRequest.username` 1–64 chars), `127` (`LoginResponse.username`), `135` (`OfficerProfile.username`). Generated TS types: `web/src/lib/api-types.generated.ts:610,632,657`.
- **API Endpoints**: `api/main.py:1041-1160` (`POST /auth/login`, `GET /auth/me`), error messages `"Invalid username or password."` (`1053,1084,1122`).
- **CLI**: `api/manage.py:43-76,136,143,146,186-232` (`create-officer --username`, `list-officers`, `deactivate-officer --username`, `reset-password --username`; audit payloads log `{"username": ...}`).
- **Web BFF & UI**: `web/src/lib/schemas.ts:249,259,273`; `web/src/app/api/auth/login/route.ts:47`; `web/src/components/LoginView.tsx:34,50-62,90,146-150` (`name="username"`, `autoComplete="username"`); `web/src/components/AppShell.tsx:139` (displays `officer.username`).
- **Tests & Scripts**: `tests/test_api.py`, `tests/test_security_day20.py`, `tests/test_repository_contract.py`, `api/smoke.py:189-232,342-347,619-677`, `scripts/post_deploy_check.py:7,98-100,151,237,259-269`, `web/e2e/helpers.ts:20-54`, `web/src/test/bff.test.ts:120,129`, `web/src/test/pages.test.tsx:99,132,318`.
- **Docs**: `README.md`, `reports/api_design.md`, `reports/security_design.md`.

### Current Password Policy & Enforcement
- **Policy (`api/security.py:28-29,56-64`)**: `MIN_PASSWORD_LEN = 12`, `MAX_PASSWORD_LEN = 128`, rejects non-str and `\x00`. **No complexity rules** (uppercase, lowercase, digit, symbol) and no breached-password/email-similarity check.
- **Hashing (`api/security.py:22-27,67-116`)**: `hashlib.scrypt` (`N=16384, r=8, p=1`, 16-byte salt).
- **Creation / Reset**: Enforced in `hash_password()` / `validate_password_policy()` called by `api/manage.py:33,55,222`.
- **Login (`api/schemas.py:112-117`, `web/src/lib/schemas.ts:250`)**: Only checks non-empty, `<= 128` chars, no `\x00` (so existing accounts with shorter legacy passwords could still attempt login, though none can be created < 12 chars).

---

## 4. UI Inventory & UX Critique

### Routes (`web/src/app/`)
- `/` (`page.tsx` + `(app)/page.tsx`) -> redirects to `/applications` or `/admin`
- `/login` (`(auth)/login/page.tsx`) -> `LoginView` (220 lines)
- `/applications` (`(app)/applications/page.tsx`) -> `ApplicationsListView` (394 lines)
- `/applications/new` (`(app)/applications/new/page.tsx`) -> `NewApplicationView` (530 lines)
- `/applications/[id]` (`(app)/applications/[id]/page.tsx`) -> `ApplicationDetailView` (1020 lines)
- `/admin` (`(app)/admin/page.tsx`) -> `AdminAuditView` (492 lines)
- BFF routes: `/api/auth/{login,logout,me}/route.ts`, `/api/bff/[...path]/route.ts`

### Components & Shared UI (`web/src/components/`)
- **Shell & Infra**: `AppShell.tsx` (164), `ServerWaking.tsx` (258), `SsrWakingRecovery.tsx` (45), `RateLimitCountdown.tsx` (43).
- **Views & Panels**: `ApplicationDetailView.tsx` (1020 — monolithic), `ReviewTabPanel.tsx` (809 — monolithic), `NewApplicationView.tsx` (530), `AdminAuditView.tsx` (492), `DecisionPanel.tsx` (474), `ApplicationsListView.tsx` (394), `LoginView.tsx` (220), `AuditTabPanel.tsx` (181), `RuleDetailDialog.tsx` (157).
- **Shared `ui/`**: `Banner.tsx` (17), `Button.tsx` (56), `DataDisplay.tsx` (189), `FormControls.tsx` (208), `Interactive.tsx` (312).
- **Styling**: Tailwind CSS v4 (`@import "tailwindcss";` in `globals.css`), light-only (`color-scheme: light`), system sans font, slate/blue palette, `:focus-visible` 2px `#1d4ed8`, `tabular-nums`, reduced-motion and `@media print` rules. No centralized design-token CSS variables.
- **Navigation**: Flat horizontal `<nav>` in `AppShell.tsx:109-134` with `flex-wrap`. **No hamburger or mobile drawer menu.**
- **Accessibility**: `web/src/test/a11y.test.tsx` runs `axe-core` on all 7 main views/panels (with `color-contrast` disabled in jsdom).
- **Bundle Size**: `web/.next` exists locally, but no bundle-analyzer report is checked in; `next.config.ts` uses `output: "standalone"`.
- **Screenshots (`reports/ui/`)**: 15 documented in `reports/ui/README.md`, plus 2 stale files in git (`13_mobile_list.png`, `14_mobile_review.png`).

### Candid Page-by-Page UX Weaknesses (from Code & 8 Inspected Screenshots)
- **Global (`Button.tsx:53`, `AppShell.tsx:25,100-154`)**:
  - **Bug in `Button.tsx:53`**: Wrapping `{children}` in `<span>` breaks `inline-flex` on icon+text buttons — in `02_list.png`, `12_admin_verify.png`, `14_mobile_list.png`, `15_mobile_review.png`, icons (`Refresh`, `Verify audit chain`, `Log out`, `Previous`, `Next`, `Print review`) stack **above** their text on 2 lines!
  - **Mobile header (`14_mobile_list.png`, `15_mobile_review.png`)**: Without a hamburger menu, the header wraps into 3 rows (~160px tall), crowding mobile viewports.
  - **Footer (`AppShell.tsx:25`)**: Leaks internal milestone `"Day 21 Officer Portal"`.
- **`/login` (`01_login.png`)**: Hardcoded `"Portfolio demo"` top banner; no "Forgot password?" link or password-reset flow.
- **`/applications` (`02_list.png`, `14_mobile_list.png`)**: No search input (applicant name, employer, or ID) or sort controls—only a single status dropdown. Sparse table with large empty space when few rows exist.
- **`/applications/new` (`03_new_application.png`)**: "Fictional Demo Presets" card dominates the top of the intake form; raw ML feature inputs ("External Bureau Score 1/2") sit in a `"Model inputs (demo)"` accordion; no formatted PKR preview on numeric inputs.
- **`/applications/[id]` (`04_document_upload.png`, `05_review_risk_and_factors.png`, `15_mobile_review.png`)**:
  - `ApplicationDetailView.tsx` (1020 lines) and `ReviewTabPanel.tsx` (809 lines) are oversized monoliths.
  - Upload card hardcodes `"Demo Mode"` and `"SYNTHETIC DOCUMENT - DEMO ONLY"`.
  - On mobile (`15_mobile_review.png`), the 4 tabs wrap across two lines (`Summary` / `Document & Scoring v1` above `Review` / `Audit 4`), visually detaching the active tab underline.
- **`/admin` (`12_admin_verify.png`)**: No user-management UI (create/invite, list, deactivate, reset password)—admins are told in `AdminAuditView.tsx:202` to use the server CLI.

---

## 5. Production Risks (Real Documents & Borrower PII)

1. **PII Egress to Third-Party LLM (Gemini)**: `src/extract.py:332,350` sends **100% of `pypdf` extracted text** (CNIC, bank account, home address, phone, salary) to Gemini. `agent/memo.py` sends applicant/employer names and financial figures. Requires DPA/zero-retention API tier or PII redaction/local extraction before LLM calls.
2. **Broken Access Control (No Tenant / Case Scoping)**: `GET /applications` (`api/main.py:1254`) and `GET /applications/{id}` (`1281`) allow **any** `officer` or `senior_officer` to list, view, score, and decide **every** application in the DB, regardless of `created_by`, branch, or assignment.
3. **Unencrypted PII at Rest & Indefinite Retention**: `documents.content` (`bytea`), `applications`, `score_results`, and `decisions` are stored in plaintext Postgres columns (only disk/provider-level encryption in Neon). Old document versions are never purged; `DiskLLMCache` (`models/llm_cache/`) stores full LLM responses on disk if active.
4. **Scanned / Image-Only PDFs**: `extract_pdf_text` (`src/extract.py:308-312`) uses `pypdf` only (no OCR). Real-world scanned salary slips return empty text -> `reason="no_text"` -> `needs_review` with no extracted income.
5. **Logging & Error Leakage**: `scrub_sensitive_text` scrubs secrets/keys, not borrower PII. Unhandled exceptions or `extract_node_error` messages could surface filenames or snippets if not carefully bounded.
6. **Model Input Coverage (~13 / 205 features)**: `build_model_feature_row` (`agent/nodes.py:252-310`) populates only ~13 features (`AMT_*`, `DAYS_EMPLOYED`, 10 `model_inputs` keys); the remaining ~192 Home Credit features are `NaN`/`None`, limiting real-world predictive validity.
7. **Regulatory & Compliance Risks (Risk Notes Only)**: Sending unredacted borrower financial/identity documents to external LLM APIs, retaining raw payslips indefinitely without purge/consent tracking, and lack of case-level RBAC create data-protection (e.g., Pakistan PECA / banking secrecy / GDPR-equivalent) and fair-lending audit risks.

---

## 6. Minimal-Diff Plan (Ordered)

### P1 — Email Login & Strict Password Policy
- **Migration (`003_email_auth.sql`, additive)**: Add `email TEXT` (nullable first, backfill from `username` or require valid email, then `UNIQUE INDEX idx_{SCHEMA}_officers_email_lower ON {SCHEMA}.officers (lower(email))`), keep `username` temporarily for backward compatibility or make nullable.
- **Backend**: `api/security.py` (add complexity checks: >=12 chars, upper, lower, digit, symbol, not equal to email local-part); `api/schemas.py` (`LoginRequest.email`, `LoginResponse.email`, `OfficerProfile.email`); `api/repository.py` (`get_officer_by_email`); `api/main.py` (`/auth/login`, `/auth/me`); `api/manage.py` (`--email`).
- **Web**: `web/src/lib/schemas.ts`, `web/src/app/api/auth/login/route.ts`, `web/src/components/LoginView.tsx` (`type="email"`, `autoComplete="email"`), `AppShell.tsx` (display `officer.email`).
- **Tests to update**: `tests/test_api.py`, `tests/test_security_day20.py`, `tests/test_repository_contract.py`, `api/smoke.py`, `scripts/post_deploy_check.py`, `web/e2e/helpers.ts`, `web/src/test/bff.test.ts`, `web/src/test/pages.test.tsx`.

### P2a / P2b — Document Modes & PII Controls
- **Config & Path Guard**: Replace binary `DEMO_MODE` gating with explicit `DOCUMENT_MODE=synthetic|production` (or `ALLOW_REAL_DOCUMENTS` + `DEMO_MODE` compat). Always call `register_allowed_slip_dir(settings.upload_dir)` and `sweep_stale_temp_pdfs(settings.upload_dir)` in `api/deps.py` regardless of mode!
- **Validation**: Make `DEMO_MARKER` check conditional on `synthetic` mode; keep `%PDF-`, size limit, and page-count bounds. Surface clear `no_text` / scanned-PDF guidance.
- **PII Controls**: Add pre-LLM PII redaction/masking (CNIC/IBAN/phone patterns) before sending `slip_text` to Gemini; disable `DiskLLMCache` in production; add `document_retention_days` purge CLI/job and optional `created_by`/assignment scoping.
- **Tests to update**: `tests/test_api.py` (add `DEMO_MODE=false` end-to-end upload->score test!), `tests/test_day23_packaging_and_guards.py`, `web/e2e/e3-documents-missing.spec.ts`.

### P3 — Invites, Password Reset & Admin User Management
- **Migration (`004_officer_invites_resets.sql`, additive)**: `officer_tokens` table (hashed one-time invite/reset tokens, `expires_at`, `used_at`), `must_change_password BOOLEAN DEFAULT FALSE`.
- **Backend**: Admin endpoints (`GET /admin/officers`, `POST /admin/officers/invite`, `POST /admin/officers/{id}/deactivate`, `POST /admin/officers/{id}/reset-password`) + public `POST /auth/accept-invite`, `POST /auth/forgot-password`, `POST /auth/reset-password` (SMTP/console dev adapter; secrets via env only).
- **Tests**: New unit + integration tests for token expiry, single-use, role enforcement (`admin` only), and secret redaction.

### P4–P6 — Web UI Overhaul & Verification
- **P4 (Shell & Nav)**: Fix `Button.tsx:53` icon+text flex wrapping; add responsive mobile hamburger drawer in `AppShell.tsx`; remove `"Day 21"` footer copy; gate `Banner` and demo presets behind `health.demo_mode`.
- **P5 (Core Flows)**: Add search/sort to `ApplicationsListView`; split `ApplicationDetailView` (1020L) and `ReviewTabPanel` (809L) into focused subcomponents; update upload copy for production mode; add scrollable/clean mobile tabs.
- **P6 (Admin Users & Shots)**: Add Officer Management tab to `AdminAuditView` (invite, deactivate, trigger reset); regenerate OpenAPI + `api-types.generated.ts`; update `web/e2e/readme-shots.spec.ts` and `npm run shots` (remove stale `13_mobile_list.png` / `14_mobile_review.png`); run all offline pytest, ruff, vitest, lint, typecheck, build, `npm audit`, and `tests/test_readme_claims.py`.
