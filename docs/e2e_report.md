# LendSense Day 22 / 22b E2E Report

## Environment

| Component | Version / Status |
|---|---|
| OS | `Microsoft Windows NT 10.0.22631.0` |
| Node.js / npm | `v24.11.1` / `11.6.2` |
| Playwright | `@playwright/test` `1.66.1` (`web/playwright.config.ts`, `web/e2e/*.spec.ts`, `web/scripts/e2e.mjs`) |
| Browser (installed locally) | **Microsoft Edge `159.0.4402.55`** via Playwright `channel: "msedge"` (`E2E_BROWSER_CHANNEL`, default `"msedge"`, `"chrome"` `159.0.8154.107` fallback) — no Playwright browser download needed. |

---

## Playwright Browser Run (`npm run e2e`, `smoke_d0ba5b1cbc15`)

- **Harness:** `cd web && npm run e2e` -> `web/scripts/e2e.mjs` -> `web/scripts/e2e_stack.py`
  - Pre-flight checks the `E2E_BROWSER_CHANNEL` executable on disk before touching Neon.
  - Created isolated temporary schema `smoke_d0ba5b1cbc15`, ran migrations + `PostgresSaver` setup, and created 6 temporary officers (`officer`, `officer2`, `senior1`, `senior2`, `admin`, `lockout`) with runtime-generated random passwords passed only via child-process environment variables.
  - Started `uvicorn api.main:app --workers 1` (`DEMO_MODE=true`, `DOCS_ENABLED=false`) and production `next start`, ran all 4 specs in headless Microsoft Edge, then stopped both processes and dropped `smoke_d0ba5b1cbc15` (`leftover temp schemas=0; live child processes=0`, total `499.5 s`).
- **Trace/Video Policy:** `trace: "off"`, `video: "off"`, automatic `screenshot: "off"`. Screenshots are captured only via explicit `shot()` calls with `input[type="password"]` masked.

| Scenario | Steps Verified in Headless Edge | Result | Duration |
|---|---|---|---|
| **E1 Happy Path (`APP-0036`)** | Login as `officer1` -> create `APP-0036` sample -> upload `slip_036.pdf` -> `Run assistant` -> wait for `Ready for review` -> Review tab (`10.74%`, `low`, `approve_eligible`, `R-2.1` citation dialog open + Escape) -> `Approve` with confirmation -> `decided` -> Audit timeline -> `/applications` desktop + `390x844` mobile list & review -> logout | **PASS** | `1.9 m` |
| **E2 Injection & Four-Eyes (`APP-0015`)** | `officer1` creates `APP-0015` sample, uploads `slip_015.pdf`, scores -> Review shows quarantine copy & **zero** injected text on full page, `manual_review`, `second review`, `"This case needs a senior officer"` -> `senior1` empty-reason `Approve` refused (`Decision refused` alert), submits `Request documents` -> `Awaiting 2nd review` -> `senior1` locked on 2nd review -> `senior2` completes 2nd review -> `Documents requested` -> Audit shows both senior actors | **PASS** | `3.4 m` |
| **E3 Documents & Missing Field (`APP-0024`)** | Create `APP-0024` sample -> non-PDF rejected, `>2 MB` rejected, valid PDF without demo marker shows `"Only synthetic demo documents are accepted"` -> upload `slip_024.pdf` -> score (`Request documents`) -> submit `Request documents` -> `Documents requested` -> logout | **PASS** | `1.3 m` |
| **E4 Auth & Admin** | Wrong password generic error -> repeated failures trigger `429` lockout countdown (`\d+ s`) -> `officer1` redirected from `/admin` -> `admin` lands on `/admin`, clicks `Verify audit chain` (`Audit chain verified — OK`) -> logout -> `/admin` reload redirects to `/login` | **PASS** | `46.8 s` |

Total Playwright duration: **4 passed (`7.5 m`)**.

---

## Screenshots (`reports/ui/`)

All 15 screenshots (re-taken as cropped element/viewport shots on Day 25 via `npm run shots`) use strictly fictional demo applicants/documents with password fields masked (`1440x900` desktop / `390x844` mobile, all `<= 900 px` tall):

- `01_login.png` (`1440x900`, `25.7 KB`): ![01_login](../reports/ui/01_login.png)
- `02_list.png` (`1440x900`, `51.6 KB`): ![02_list](../reports/ui/02_list.png)
- `03_new_application.png` (`1280x900`, `59.7 KB`): ![03_new_application](../reports/ui/03_new_application.png)
- `04_document_upload.png` (`1232x444`, `29.8 KB`): ![04_document_upload](../reports/ui/04_document_upload.png)
- `05_review_risk_and_factors.png` (`1232x457`, `35.2 KB`): ![05_review_risk_and_factors](../reports/ui/05_review_risk_and_factors.png)
- `06_review_verification_and_citations.png` (`1232x900`, `106.5 KB`): ![06_review_verification_and_citations](../reports/ui/06_review_verification_and_citations.png)
- `07_rule_dialog.png` (`576x156`, `4.5 KB`): ![07_rule_dialog](../reports/ui/07_rule_dialog.png)
- `08_memo_and_decision.png` (`1232x900`, `93.3 KB`): ![08_memo_and_decision](../reports/ui/08_memo_and_decision.png)
- `09_refusal_message.png` (`1232x659`, `48.0 KB`): ![09_refusal_message](../reports/ui/09_refusal_message.png)
- `10_second_review.png` (`1232x733`, `53.1 KB`): ![10_second_review](../reports/ui/10_second_review.png)
- `11_audit_timeline.png` (`1232x649`, `48.4 KB`): ![11_audit_timeline](../reports/ui/11_audit_timeline.png)
- `12_admin_verify.png` (`1232x247`, `21.2 KB`): ![12_admin_verify](../reports/ui/12_admin_verify.png)
- `13_admin_monitoring.png` (`1232x891`, `71.3 KB`): ![13_admin_monitoring](../reports/ui/13_admin_monitoring.png)
- `14_mobile_list.png` (`390x844`, `42.8 KB`): ![14_mobile_list](../reports/ui/14_mobile_list.png)
- `15_mobile_review.png` (`390x844`, `50.7 KB`): ![15_mobile_review](../reports/ui/15_mobile_review.png)

---

## Complementary Day 22 HTTP-Level BFF Verification (`smoke_b6324be55de0`)

Prior to Day 22b's browser run (while Chromium CDN was unreachable), all 4 scenarios (`E1–E4`) were also verified directly at the HTTP/cookie-jar layer against `next start` -> FastAPI -> Neon temporary schema `smoke_b6324be55de0` (`146.11 s`, `176.05 s`, `111.20 s`, `53.17 s`; `35` audit entries verified; `0` leftover PDFs/schemas). That HTTP check is complementary to the full Microsoft Edge DOM/visual run above.


---

## P4–P7 Upgrade E2E Verification (`npm --prefix web run e2e`)

| Spec / Scenario | Coverage | Status | Notes |
|---|---|---|---|
| `e2e/p4-redesign-shots.spec.ts` | `/login` split layout, `AppShell` desktop + `390x844` mobile drawer | **PASS** (P4) | Captured `login-desktop.png`, `shell-desktop.png`, `shell-mobile-drawer.png` on temp schema |
| `e2e/p5-redesign-shots.spec.ts` | Wizard -> upload -> assistant -> list (desktop + `390x844`) | **PASS** (P5) | `49.4s` Playwright (`161.5s` total) on `smoke_247b68d31e87`; captured 8 `p5-*.png` shots |
| `e2e/p6-redesign-shots.spec.ts` (`part 1`) | Review desktop/mobile, Decision card, Audit timeline | **PASS** (P6) | Captured `p6-review-desktop.png`, `p6-decision-card.png`, `p6-review-mobile.png`, `p6-audit-timeline.png` |
| `e2e/p6-redesign-shots.spec.ts` (`part 2`, `part 3`) | Refusal, 2nd-review stepper, Admin Overview/Monitoring/Users | **Blocked by Neon DNS** | `psycopg.OperationalError` (`ep-falling-star-bi01x0g6-pooler.c-5.ap-southeast-1.aws.neon.tech` unreachable offline); covered by Vitest `p6-views.test.tsx` |
| `e2e/e1..e4` + `e2e/p7-upgrade-flows.spec.ts` | Day 22 E1–E4 + mobile drawer, change-password, forgot-password, `/admin/users`, 4-eyes | **Adapted / Pending Neon** | Updated selectors for P1 email login, P4 `Account menu`, P5 4-step wizard, P6 Admin tabs; re-run against Neon once online |
