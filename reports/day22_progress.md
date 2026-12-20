# Day 22 Progress Inventory

Generated during Part 0 inventory (`2026-12-20`).

## Baseline Integrity Snapshot (Part 0)

- `models/frozen_hashes.json` (`8/8` artifacts): `FROZEN_ARTIFACTS_OK: True`
- Directory hashes (non-pycache files):
  - `policy`: `4` files, sha256 prefix `a35b6fa7a91e320e`
  - `demo`: `129` files, sha256 prefix `b026fbcf91acf06d`
  - `agent`: `11` files, sha256 prefix `3ce996310d22ad2b`
  - `src`: `26` files, sha256 prefix `a35f615f66f10b32`
- `public.policy_rules`: `56` rows, snapshot sha256 `dfb48a8f146da2170647990e377a64e3deb26a81341ff72f0e439356fe3b87ed`
- `app` schema row counts (untouched): `officers=5, revoked_tokens=0, applications=0, documents=0, score_results=0, decisions=0, audit_log=8, schema_migrations=1`
- Temporary schemas remaining in Neon: `[]` (dropped leftover `smoke_470eba535c57` from interrupted prior run)

## Test & Gate Baseline (Part 0)

- `cd web && npm run lint`: **PASS** (`0` errors)
- `cd web && npm run typecheck`: **PASS** (`tsc --noEmit`, `0` errors)
- `cd web && npm test`: **PASS** (`7` files, `32/32` tests passing)
- `.\.venv\Scripts\python.exe -m pytest tests/test_api.py -q`: **PASS** (`20/20` passed)

## Checklist Status

| Item | Description | Status | Evidence / Notes |
|---|---|---|---|
| **Part 1 — Review & Decision** | | | |
| R1 | Review packet fetch via BFF + Zod + 4 states | **DONE** | `web/src/components/ReviewTabPanel.tsx`, `web/src/lib/schemas.ts` (`ReviewPacketSchema`) |
| R2 | Advisory banner ("Advisory only. A human officer decides.") | **DONE** | `web/src/components/ReviewTabPanel.tsx` |
| R3 | Recommendation card (5 labels, second review, rule IDs) | **DONE** | `web/src/components/ReviewTabPanel.tsx`, `web/src/lib/format.ts` |
| R4 | Risk panel (verbatim %, SVG bar 13.2%/29.0%, captions) | **DONE** | `web/src/components/ReviewTabPanel.tsx` (`RiskGaugeSvg`) |
| R5 | Verification table + mobile cards, quarantine hides doc text | **DONE** | `web/src/components/ReviewTabPanel.tsx`, `api/main.py` (`verification_checks`) |
| R6 | Top-5 factors bars + associations-not-causes note | **DONE** | `web/src/components/ReviewTabPanel.tsx` |
| R7 | Two policy citation groups + lazy cached `RuleDetailDialog` | **DONE** | `web/src/components/ReviewTabPanel.tsx`, `web/src/components/RuleDetailDialog.tsx` |
| R8 | Memo (plain text, AI draft/Template badge, Copy, notes) | **DONE** | `web/src/components/ReviewTabPanel.tsx` |
| D1 | Decision panel role/state visibility + read-only explanations | **DONE** | `web/src/components/DecisionPanel.tsx` |
| D2 | 4 actions, override rationale hint/counter, confirm dialog | **DONE** | `web/src/components/DecisionPanel.tsx` |
| D3 | Inline focused `422/403/409` refusals, double-submit guard, `401` redirect | **DONE** | `web/src/components/DecisionPanel.tsx` |
| D4 | Outcome display, cache refresh, first-review summary, four-eyes lock | **DONE** | `web/src/components/DecisionPanel.tsx`, `ApplicationDetailView.tsx` |
| T1 | Vitest + MSW + axe tests for Review & Decision | **DONE** | `web/src/test/review-decision.test.tsx` (4), `web/src/test/a11y.test.tsx` (Review axe) |
| **Part 2 — Audit, Admin, Launcher, UX/A11y** | | | |
| A1 | Audit tab (whitelist mapping, Karachi time, hash/seq) + Summary/Doc reuse | **DONE** | `web/src/components/AuditTabPanel.tsx`, `ApplicationDetailView.tsx`, `format.ts` |
| A2 | Admin page (`/admin`, admin only, Verify audit chain, 401/403/429) | **DONE** | `web/src/components/AdminAuditView.tsx`, `web/src/app/(app)/admin/page.tsx` |
| L1 | Local dev launcher `python -m api.dev` + test | **DONE** | `api/dev.py`, `tests/test_api.py` (`test_day22_dev_launcher_validation_and_no_secrets_printed`) |
| U1 | UX/a11y, 360px cards, print CSS, lazy-loading, bundle measurement | **DONE** | `web/src/app/globals.css`, `ApplicationDetailView.tsx`, `ReviewTabPanel.tsx` |
| T2 | Tests for Audit, Admin, no `dangerouslySetInnerHTML`/secret `NEXT_PUBLIC_*`, axe | **DONE** | `web/src/test/audit-admin.test.tsx` (3), `web/src/test/a11y.test.tsx` (Audit+Admin axe) |
| **Part 3 — E2E & Documentation** | | | |
| E0 | E2E harness (`web/scripts/e2e.mjs`, `e2e_stack.py`, `playwright.config.ts`) | **DONE** | `npx playwright test --list` finds 4 specs; `npm run e2e` clean preflight |
| E1–E4 | Playwright specs (`e1..e4*.spec.ts`) execution | **PARTIAL** | Specs authored, linted, typechecked, listed; Chromium CDN download blocked/timed out, so all 4 flows were verified end-to-end via real-stack Next BFF + FastAPI + Neon (`live_check_day22.py`) |
| S1 | 14 screenshots in `reports/ui/` | **MISSING** | Blocked by Chromium CDN download failure (`storage.googleapis.com` / `cdn.playwright.dev`); no fake screenshots generated |
| DOC | `reports/e2e_report.md`, `reports/results.md`, `README.md` (Screenshots + Progress Log + two-terminal run) | **DONE** | Updated `reports/e2e_report.md`, `reports/ui_design.md`, `reports/api_design.md`, `reports/results.md`, `web/README.md`, `README.md` |

## Exact Next Step

Wait for `npx playwright install chromium` (`task-1328`) to finish or fail, then either run `npm run e2e` (if Chromium installs) or run the real-stack BFF live check (`live_check_day22.py`) and finish `DOC` (`reports/e2e_report.md`, `reports/results.md`, `README.md`) + `VERIFY`.

---

## Day 22b Completion Update

- **E1–E4 Browser Specs:** **DONE** (`4 passed (7.5 m)` in Microsoft Edge `159.0.4402.55` on temporary schema `smoke_d0ba5b1cbc15`, harness total `499.5 s`, cleanly dropped).
- **S1 Screenshots:** **DONE** (all 14 PNGs captured in `reports/ui/`, sizes `25,792 B` to `412,690 B`, desktop `1440x900+` and mobile `390x844+`).
- **Real UI Fixes & Regression Tests (Day 22b):**
  1. `web/src/components/SsrWakingRecovery.tsx`: `SsrRecoveryProbe` now triggers `router.refresh()` strictly once (`triggeredRef`) when `/api/bff/health` succeeds on the initial probe, preventing the SSR waking screen from stalling when `/health` is fast while `/auth/me` timed out.
  2. `web/src/components/ApplicationDetailView.tsx`: Added `detailInFlightRef` guard on background 2s polling (prevents overlapping `GET /applications/{id}` requests from saturating the 4-connection Neon pool) and avoided wiping out already-loaded tabs on transient `503` background polls.
  3. Added regression test in `web/src/test/form-and-upload.test.tsx` (`33/33` Vitest passing).
- **Test-Code Fixes (Day 22b):**
  1. `web/e2e/helpers.ts`: Added `waitUntil: "networkidle"` + `toHaveValue` guard on login/new-application forms to avoid filling controlled inputs before SSR hydration, and added `503` waking-alert retry in `loginAndLand()`.
  2. `web/e2e/e2-injection-four-eyes.spec.ts`: Updated status badge regex to match `"Awaiting 2nd review"` (`/awaiting.?(second|2nd).?review/i`).
