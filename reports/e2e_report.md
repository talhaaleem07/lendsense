# LendSense Day 22 E2E Report

## Environment

| Component | Version / Status |
|---|---|
| OS | `Microsoft Windows NT 10.0.22631.0` |
| Node.js / npm | `v24.11.1` / `11.6.2` |
| Playwright | `@playwright/test` `1.66.1` (`playwright.config.ts`, `web/e2e/*.spec.ts`, `web/scripts/e2e.mjs`) |
| Chromium browser | **Not installed (blocked)** — `npx playwright install chromium` failed due to CDN timeouts/DNS (`ETIMEDOUT` on `storage.googleapis.com`, `ENOTFOUND` on `cdn.playwright.dev`, stalled >4 min on retry without creating a `chromium-*` binary). Per task instructions, browser execution was stopped cleanly and no fake screenshots were generated. |

---

## Playwright Suite & Harness (Ready to Run)

- **Harness:** `cd web && npm run e2e` -> `web/scripts/e2e.mjs` -> `web/scripts/e2e_stack.py`
  - Pre-flight aborts before touching Neon if Chromium is missing.
  - Creates isolated temporary schema `test_<uuid>`, runs migrations + `PostgresSaver` setup, creates 6 temporary officers (`officer`, `officer2`, `senior1`, `senior2`, `admin`, `lockout`) with runtime-generated random passwords passed strictly via child-process environment variables.
  - Starts `uvicorn api.main:app --workers 1` (`DEMO_MODE=true`, `DOCS_ENABLED=false`) and production `next start`, runs `npx playwright test`, and always stops processes + drops the temporary schema in `finally`.
- **Trace/Video Policy:** `trace: "off"` (so typed passwords never enter trace logs); `video: "retain-on-failure"`, `screenshot: "only-on-failure"` under git-ignored `web/test-results/`. Login screenshots mask `input[type="password"]`.

| Spec | File | Status |
|---|---|---|
| E1 Happy path (`APP-0036`) | `web/e2e/e1-happy-path.spec.ts` | Authored, linted, typechecked, listed (`npx playwright test --list`); **not executed** (no Chromium binary) |
| E2 Injection & four-eyes (`APP-0015`) | `web/e2e/e2-injection-four-eyes.spec.ts` | Authored, linted, typechecked, listed; **not executed** (no Chromium binary) |
| E3 Upload errors & missing field (`APP-0024`) | `web/e2e/e3-documents-missing.spec.ts` | Authored, linted, typechecked, listed; **not executed** (no Chromium binary) |
| E4 Auth lockout & admin verify | `web/e2e/e4-auth-and-admin.spec.ts` | Authored, linted, typechecked, listed; **not executed** (no Chromium binary) |

### Planned Screenshot Matrix (`reports/ui/`, pending Chromium)

Target files configured in `web/e2e/*.spec.ts` (`1440x900` desktop, `390x844` mobile for `13`/`14`):
`01_login.png`, `02_list.png`, `03_new_application.png`, `04_document_upload.png`, `05_review_risk_and_factors.png`, `06_review_verification_and_citations.png`, `07_rule_dialog.png`, `08_memo_and_decision.png`, `09_refusal_message.png`, `10_second_review.png`, `11_audit_timeline.png`, `12_admin_verify.png`, `13_mobile_list.png`, `14_mobile_review.png`.

---

## Real-Stack E1–E4 Live Verification (Next.js Production BFF -> FastAPI -> Neon)

Because Chromium could not be downloaded, all 4 E2E flows were exercised end-to-end against the real running stack (production `next start` BFF with `HttpOnly; SameSite=Strict` cookie jar + CSRF headers -> `uvicorn api.main:app` with Postgres repo & checkpointer -> Neon temporary schema `smoke_b6324be55de0` + real frozen XGBoost/calibrator + cached Gemini LLM):

| Scenario | Steps Verified | Result | Duration |
|---|---|---|---|
| Stack Setup & Boot | Migrated `smoke_b6324be55de0` + seeded 6 temp officers (`60.1 s`); FastAPI ready (`29.56 s`); Next.js `next start` ready (`3.22 s`) | **PASS** | `92.89 s` |
| **E1 Happy Path (`APP-0036`)** | Login as `officer1` -> create `APP-CEE6598A` -> upload `slip_036.pdf` -> `POST /score?wait=false` (`202`) -> poll until `pending_review` -> verify Review (`10.74%`, `low`, `approve_eligible`, no flags, `R-2.1` citation rule lookup) -> `Approve` -> `decided` -> Audit sequence (`application_created`, `document_uploaded`, `score_run`, `decision_submitted`) -> logout | **PASS** | `146.11 s` |
| **E2 Injection & Four-Eyes (`APP-0015`)** | `officer1` creates `APP-B81C251B`, uploads `slip_015.pdf`, scores -> Review verifies `injection_present` detail `"Document contained instruction-like text and was quarantined."` and **zero** leaked injected strings in JSON -> `officer1` `approve` blocked (`403`) -> `senior1` empty-reason `approve` refused (`422 decision_refused`) -> `senior1` submits `request_documents` -> `awaiting_second_review` -> `senior1` blocked on second review (`422`) -> `senior2` completes second review -> `documents_requested` -> Audit lists distinct actors `['SEN-E2E1', 'SEN-E2E2']` | **PASS** | `176.05 s` |
| **E3 Documents & Missing Field (`APP-0024`)** | Upload errors on `APP-A675AD4C`: non-PDF (`415`), `>2 MB` (`413`), valid PDF without demo marker (`422 demo_document_rejected`) -> upload `slip_024.pdf` -> score (`request_documents`) -> submit `request_documents` -> `documents_requested` | **PASS** | `111.20 s` |
| **E4 Auth & Admin** | Repeated wrong passwords on throwaway account -> `429` lockout (`Retry-After` present) -> `officer1` blocked from `/admin` (`307`) & `/api/bff/admin/audit/verify` (`403`) -> `admin` verifies chain (`OK`, `total_entries=35`) -> logout -> replayed cookie returns `401` | **PASS** | `53.17 s` |
| Cleanup | Stopped `next start` & `uvicorn`, verified `0` leftover PDFs in `api_uploads/`, dropped `smoke_b6324be55de0`, confirmed `temp_schemas_remaining=[]` and `app` counts unchanged | **PASS** | — |
