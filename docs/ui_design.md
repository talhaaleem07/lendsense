# LendSense Officer Web UI Design — Day 21 (Part 1)

> **Demo Disclaimer:** Portfolio demo using synthetic applicants (`web/public/demo/samples.json`) and fictional documents (`web/public/demo/slips/`) only. Assistant risk estimates and policy citations are strictly advisory; human underwriting officers hold final decision authority.

---

## 1. Architecture Overview

The browser never talks to FastAPI directly and never holds the bearer JWT. Next.js 16 (App Router, React 19, TypeScript strict, Tailwind CSS v4) acts as a Backend-for-Frontend (BFF) over a server-only origin (`API_BASE_URL`, zero `NEXT_PUBLIC_*` exposure).

```mermaid
flowchart LR
    B["Officer Browser (React Client Components)"] -->|"Same-origin cookies + X-Requested-With"| P["Next.js Proxy (CSP Nonce + Route Guards)"]
    P --> R["Next.js App Router / BFF Handlers (/api/auth/*, /api/bff/*)"]
    R -->|"Authorization: Bearer JWT (from HttpOnly cookie)"| API["FastAPI Backend (api/main.py)"]
    API --> PG[("Neon Postgres (app schema + pgvector policy_rules)")]
    API --> LG["LangGraph Worker Thread (scoring_semaphore)"]
```

---

## 2. Session, BFF, CSRF & CSP Security Model

| Control | Choice & Implementation | Rationale |
|---|---|---|
| **Token Custody** | `POST /api/auth/login` exchanges credentials with FastAPI and stores `access_token` strictly inside cookie `lendsense_session` (`HttpOnly`, `SameSite=Strict`, `Path=/`, `Secure` when `NODE_ENV=production`, `Max-Age <= token expires_in`). Browser receives only `{ officerId, role, expiresAt }`. | Prevents XSS from exfiltrating JWTs via `document.cookie`, `localStorage`, `sessionStorage`, React state, or URL parameters. |
| **Strict BFF Allow-List** | `/api/bff/[...path]` (`web/src/lib/bff-security.ts`) permits only an explicit matrix of `(method, segments, allowedQueryKeys, timeoutMs)` pairs; rejects unknown paths, path traversal, or `.`/`..` segments with `404`. Auth endpoints (`/auth/*`) are exposed exclusively under `/api/auth/{login,logout,me}`. | Prevents SSRF and arbitrary upstream API surface exposure; stops browser callers from probing or smuggling cookies upstream (`cookie` and hop-by-hop headers are stripped). |
| **CSRF Defense** | Every non-`GET` route under `/api/auth/*` and `/api/bff/*` requires both `X-Requested-With: lendsense-web` and a same-origin `Origin` / `Sec-Fetch-Site: same-origin` check (`403 csrf_rejected` on failure), alongside `SameSite=Strict`. | Defense in depth: simple cross-site HTML forms or tags cannot set custom headers, and browsers enforce same-origin checks before CORS preflight. |
| **Content Security Policy & Headers** | `web/src/proxy.ts` (Next.js 16 proxy replacement for `middleware.ts`) generates a fresh `128-bit` `crypto.getRandomValues` nonce per request (`default-src 'self'; script-src 'self' 'nonce-<nonce>' ...; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'; form-action 'self'`), sets `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, and `Cache-Control: no-store` on `/api/*` and authenticated pages. | Blocks inline script injection, clickjacking, MIME sniffing, referrer leakage, and cached PII on shared workstations. Zero `dangerouslySetInnerHTML` exists anywhere in `web/`. |
| **Bounded Uploads & Envelope Mapping** | `/api/bff/applications/{id}/documents` streams request bodies with a hard abort at `2 MB + 128 KB` multipart overhead (`413`), and maps non-JSON or malformed upstream errors safely into the standard `{ error: { code, message, request_id } }` envelope without reflecting stack traces. | Prevents OOM exhaustion in the BFF process and prevents upstream error leakage. |

### Allow-Listed BFF Routes (`/api/bff/[...path]`)

- `GET /api/bff/health` -> `GET /health` (unauthenticated health probe for cold-start detection)
- `GET /api/bff/applications` -> `GET /applications` (`status`, `limit`, `offset`)
- `POST /api/bff/applications` -> `POST /applications`
- `GET /api/bff/applications/{id}` -> `GET /applications/{id}` (`^[A-Za-z0-9_-]{1,64}$`)
- `POST /api/bff/applications/{id}/documents` -> `POST /applications/{id}/documents` (`multipart/form-data`, bounded)
- `POST /api/bff/applications/{id}/score` -> `POST /applications/{id}/score` (`force`, `wait`)
- `GET /api/bff/applications/{id}/review` -> `GET /applications/{id}/review` (prepared for Day 22)
- `POST /api/bff/applications/{id}/decision` -> `POST /api/bff/applications/{id}/decision` (prepared for Day 22)
- `GET /api/bff/applications/{id}/audit` -> `GET /applications/{id}/audit` (prepared for Day 22)
- `GET /api/bff/policy/rules` & `GET /api/bff/policy/rules/{rule_id}` (`^R-\d{1,2}\.\d{1,2}$`)
- `GET /api/bff/admin/audit/verify` -> `GET /admin/audit/verify` (prepared for Day 22)

---

## 3. Route Map & Role Visibility

The API always enforces RBAC (`403 forbidden`) from verified JWT claims; the UI hides/redirects links for clarity using upstream `/auth/me` verification in `src/proxy.ts` and `(app)/layout.tsx`.

| Route | Purpose (Day 21 Status) | `officer` / `senior_officer` | `admin` | Unauthenticated |
|---|---|---|---|---|
| `/` | Server redirect based on session cookie presence | Redirects `/applications` | Redirects `/applications` (app layout/nav directs admin) | Redirects `/login` |
| `/login` | Username + password sign-in, toggle visibility, 429 lockout countdown, cold-start panel | Redirects `/applications` | Redirects `/admin` | Rendered |
| `/applications` | Application table (mobile card view < md), status filter, pagination, scoring auto-refresh | Visible | Hidden from nav (`R-1.4` separation of duties) | Redirects `/login` |
| `/applications/new` | Intake form synced with OpenAPI (`ApplicationCreate`), collapsible model inputs, 6 fictional presets + PDF downloads | Visible | Hidden from nav | Redirects `/login?next=/applications/new` |
| `/applications/[id]` | Header + **Summary** tab (intake, declared vs verified income, timeline), **Document & Scoring** tab (PDF upload, async scoring, progress), **Review** & **Audit** Day 22 placeholders | All 4 tabs (`Summary`, `Document & Scoring`, `Review` placeholder, `Audit` placeholder) | `Summary` only (placeholders/document hidden) | Redirects `/login?next=/applications/[id]` |
| `/admin` | Audit-chain verification placeholder (`Coming in Day 22`) | Redirects `/applications` | Visible | Redirects `/login?next=/admin` |

---

## 4. Asynchronous Scoring Flow & Stale Recovery

Calling `POST /api/bff/applications/{id}/score?wait=false` avoids hitting HTTP/BFF gateway timeouts while LLM extraction, RAG policy lookup, and narrative memo generation execute under `scoring_semaphore`.

```mermaid
sequenceDiagram
    participant U as "Officer (Browser)"
    participant BFF as "Next.js BFF (/api/bff)"
    participant API as "FastAPI API"
    participant DB as "Postgres"

    U->>BFF: "Click Run assistant -> POST .../score?wait=false"
    BFF->>API: "POST /applications/{id}/score?wait=false"
    API->>DB: "Atomic claim_for_scoring -> status=scoring"
    API-->>BFF: "202 {application_id, status: scoring}"
    BFF-->>U: "202 Accepted (Stage 2 active)"
    loop Poll every 2s (paused if tab hidden; stop at 3m)
        U->>BFF: "GET /api/bff/applications/{id}"
        BFF->>API: "GET /applications/{id}"
        API-->>BFF: "200 Detail {status, latest_score, last_score_error}"
        BFF-->>U: "Update progress step or error alert"
    end
    Note over U,DB: "On pending_review: show Ready for review card; on document_uploaded + last_score_error: display safe error code & allow retry"
```

- **Polling discipline:** `ApplicationDetailView` stops polling on unmount, pauses automatically when `document.visibilityState === "hidden"`, triggers an immediate tick on tab visibility restore, and times out gracefully after 3 minutes with a manual "Check status" button.

---

## 5. Cold-Start UX (`ServerWaking`) & Rate-Limit Handling (`429`)

- **Cold start (`ServerWakingProvider`):** Because FastAPI takes `~17–29 s` to load frozen ML artifacts and warm Postgres pools (and free-tier containers sleep when idle), any `502`/`503`/`504` or network failure triggers an accessible `role="status"` banner (`"The demo server is waking up (about 20 seconds)"`) with automated `/api/bff/health` polling along backoff intervals `[2s, 4s, 6s, 8s, 10s]` up to `90s`, after which a manual Retry error state appears.
- **SSR waking fallback:** `(app)/layout.tsx` catches upstream unavailability during SSR `/auth/me` and renders `SsrWakingRecovery`, keeping the browser logged in without bouncing to `/login`.
- **Rate limits (`429 Retry-After`):** Both login, intake submission, file upload, and scoring lock triggering controls and render `RateLimitCountdown` (`role="status"`, `aria-live="polite"`) counting down to `0` from `Retry-After`.

---

## 6. Accessibility Engineering

- Skip-to-content link (`#main-content`), semantic `<header>`, `<nav>`, `<main>`, and `<footer>` landmarks across all views.
- Zero reliance on color alone: `StatusBadge` and `ZoneBadge` pair status icons and descriptive text labels (`Low risk`, `Medium risk`, `High risk`).
- Form controls bind explicit `<label>`, `aria-invalid`, and `aria-describedby` error messages, and `/applications/new` focuses the first invalid control on submit.
- File upload drop zone supports `role="button"`, `tabIndex=0`, `Enter`/`Space` keyboard activation, and clear error feedback (`413`, `415`, `422 demo_document_rejected`).
- Motion cues (`animate-spin`, `animate-pulse`) degrade under `@media (prefers-reduced-motion: reduce)` (`web/src/app/globals.css`), and all layouts reflow down to `360px` viewports (`table` on desktop, stacked cards on mobile).
- Offline `axe-core` checks across `LoginView`, `ApplicationsListView`, `NewApplicationView`, and `ApplicationDetailView` passed with zero violations.

---

## 7. Scope Boundary & Known Limitations

- **Deferred to Day 22:** Full `/applications/[id]` Review tab (top-5 risk factors with association disclaimer, clickable policy citations via `/policy/rules`, narrative memo viewer, human decision form + four-eyes conflict messaging), Audit timeline tab (`/applications/{id}/audit`), `/admin` audit-chain verification UI (`/admin/audit/verify`), and headless Chromium Playwright E2E tests + screenshots.
- **Document history granularity:** `GET /applications/{id}` returns only `latest_document` (with incrementing `version`), so superseded upload metadata is recorded in `audit_log` (visible via Day 22 Audit tab) rather than listed inline on the Document tab.
- **Session management:** Cookie carries the short-lived HS256 JWT without refresh tokens; active sessions expire after `JWT_TTL_MINUTES` (`30 min`) and trigger clean re-authentication (`/login?reason=expired`).
- **Rate limiting & push:** Rate limiting (`slow-sliding-window`) and `scoring_semaphore` remain per-process in FastAPI; async progress uses HTTP `2s` polling rather than SSE or WebSockets.
- **Client bundle footprint:** Combining Next.js 16 / React 19 shared chunks (`130.4 kB` gzipped), Next legacy polyfills (`38.7 kB` gzipped), and client-side Zod validation (`37.6 kB` gzipped) places interactive route First Load JS at `225.0–233.1 kB` gzipped when counting `polyfillFiles` (`186.3–194.4 kB` excl. polyfills), slightly above the `200 kB` target.
- **Validation scope:** Demo data and synthetic documents only; not intended for production lending.

---

## 8. Day 22 — Part 2: Review, Decision, Audit, Admin, E2E

### 8.1 Final Route Map & Role Visibility

The API stays the authority for every permission (`403`/`422 decision_refused`); the UI only hides or explains.

| Route / Tab | `officer` | `senior_officer` | `admin` | Unauthenticated |
|---|---|---|---|---|
| `/login` | Redirects `/applications` | Redirects `/applications` | Redirects `/admin` | Rendered |
| `/applications`, `/applications/new` | Visible | Visible | Hidden from nav (`R-1.4`) | Redirects `/login?next=…` |
| `/applications/[id]` → Summary | Visible | Visible | Visible | Redirects `/login?next=…` |
| `/applications/[id]` → Document & Scoring | Visible | Visible | Hidden | — |
| `/applications/[id]` → Review (incl. decision panel) | Visible; panel read-only with "This case needs a senior officer" on quarantine / escalation / second review | Visible; second review only for a *different* senior officer | Never rendered | — |
| `/applications/[id]` → Audit | Visible | Visible | Hidden | — |
| `/admin` | Redirected away | Redirected away | Visible (landing page) | Redirects `/login?next=/admin` |

### 8.2 Review Packet Rendering Rules

- Fetched through `GET /api/bff/applications/{id}/review` and validated with `ReviewPacketSchema` (zod); a schema mismatch shows a generic error and logs a code only.
- States: not scored (link to the Document tab), scoring (reuses polling), ready, error (generic message + retry).
- Sections, each with a heading/landmark: advisory banner; recommendation card (all five labels with plain-language explanations, second-review flag, governing rule IDs); risk panel; verification table (cards on narrow screens); top-5 factors; policy citations; memo; decision panel.
- **Risk number:** `calibrated_risk_display` is rendered verbatim — never recomputed or re-rounded. The SVG bar (`role="img"` + text alternative) marks the 13.2 % and 29.0 % boundaries (from `GET /policy/rules`) and the applicant's marker; the zone is always printed as text. Captions: "The risk number comes only from the credit model" and the 205-input demo note.
- **Injection quarantine:** the row shows only "Document contained instruction-like text and was quarantined." plus the rule IDs. The API's additive `verification_checks` already forces that detail string, so no document text ever reaches the browser.
- **Factors:** signed CSS/SVG bars, direction text ("raises risk"/"lowers risk"), values exactly as returned, plus the associations-not-causes note.
- **Citations:** "Rules applied (deterministic)" (with the reason from `rule_reasons`) and "Related rules retrieved (supporting evidence)" are separate groups. Each rule ID button opens a lazily loaded `RuleDetailDialog` (focus trap, Escape closes, focus returns to the trigger, in-memory cache).
- **Memo:** plain text (`white-space: pre-wrap`), "AI draft"/"Template" badge from `memo_source`, Copy button, verification note, and a collapsible list of processing notes by code only.
- No `dangerouslySetInnerHTML` anywhere; all API/LLM text is rendered as React text nodes.
- **Print:** `@media print` hides navigation, banners' chrome, tab list and the decision panel (`no-print`).

### 8.3 Decision Flow

```mermaid
flowchart TD
    A["pending_review"] --> B{"Role may act?"}
    B -- "admin" --> X["Panel hidden (R-1.4)"]
    B -- "officer on quarantine / escalation" --> Y["Read-only: This case needs a senior officer"]
    B -- "yes" --> C["Choose action + reason (counter, override hint)"]
    C --> D["Confirmation dialog"]
    D --> E["POST /api/bff/applications/{id}/decision"]
    E -- "422 decision_refused / 403 / 409" --> F["Inline role=alert, form kept, focus moved"]
    F --> C
    E -- "401" --> L["/login?reason=expired&next=…"]
    E -- "200" --> G{"status_after"}
    G -- "awaiting_second_review" --> H["First-review summary shown"]
    H --> I{"Same officer?"}
    I -- "yes" --> J["Read-only: A different senior officer must give the second review"]
    I -- "no, senior_officer" --> C
    G -- "decided / documents_requested / escalated" --> K["Decision already recorded (status + audit id)"]
```

Double submits are prevented (button disabled while submitting); after success, list/detail caches are refreshed.

### 8.4 Audit Event Mapping (whitelist)

Built by `formatAuditEventSentence` in `src/lib/format.ts` from whitelisted fields only; arbitrary payload JSON is never rendered.

| Event type | Sentence |
|---|---|
| `application_created` | Application submitted (amount over term). |
| `document_uploaded` | Synthetic salary slip uploaded (version, size, pages). |
| `score_run` | Underwriting assistant scored: calibrated risk (zone), recommendation. |
| `score_failed` | Scoring run did not complete (error code). |
| `score_stale_recovered` | Stale scoring lock recovered to document_uploaded (code). |
| `decision_submitted` | Decision recorded: action -> status. |
| `decision_refused` | Attempted decision (action) was refused (code). |
| `second_review` | Four-eyes second review completed (first -> second officer): action -> status. |
| any other type | Event "type" recorded at time. (type and time only) |

Each entry also shows the Asia/Karachi time, actor id, sequence number and a short hash prefix, with a note that the log is append-only and hash-chained. The same events feed the Summary tab's status timeline and the Document tab's version history.

### 8.5 Admin Page

Explains what admins can do (manage accounts by CLI, verify the audit chain) and cannot do (decide cases, `R-1.4`). "Verify audit chain" calls `GET /api/bff/admin/audit/verify` and shows OK + entry count + check time, or the first broken sequence number with an explanation; `401`/`403`/`429` (countdown) are handled. No log contents are shown.

### 8.6 Accessibility & Performance

- axe-core checks (Vitest) cover Login, List, Detail shell, Review (ready and error), Audit and Admin: zero violations.
- Dialog focus trap + focus return, `aria-live` for decision results and refusals, text + icon status (never colour alone), reduced motion respected, cards instead of wide tables below `md`, decision panel never inside a horizontal scroller.
- `ReviewTabPanel`, `AuditTabPanel` and `RuleDetailDialog` are lazy-loaded with `next/dynamic`.
- Bundle measurement method: gzip of the JS files listed per route in `.next/server/app/**/_client-reference-manifest.js` (`entryJSFiles`), plus the shared `rootMainFiles` and `polyfillFiles` from `.next/build-manifest.json`. Numbers are recorded in `reports/results.md` (Day 22). Every route's own JS is well under 200 kB gz.

### 8.7 E2E

Playwright specs `web/e2e/e1..e4*.spec.ts` and harness `web/scripts/e2e.mjs` → `web/scripts/e2e_stack.py` (temporary `test_<uuid>` schema, temporary officers, guaranteed cleanup). See `reports/e2e_report.md` for status: the Chromium download failed on this machine, so the browser run and screenshots are pending; the same E1–E4 flows were verified through the BFF with an HTTP client.

---

## 9. Day 24 Deployment & Monitoring UI Updates

- **BFF Gateway & Visitor IP (`web/src/lib/api-server.ts`, `web/src/lib/bff-security.ts`):** Every upstream BFF request strips any browser-supplied `x-gateway-key` / `x-client-ip`, attaches server-only `API_GATEWAY_KEY` as `X-Gateway-Key`, and forwards the leftmost valid public IP from `x-forwarded-for` (or `x-real-ip`) as `X-Client-IP`.
- **Cold-Start Budget (`web/src/components/ServerWaking.tsx`):** `DEFAULT_MAX_WAIT_MS` increased from `90,000 ms` to `150,000 ms` with messaging explaining the free-tier Render cold start (up to ~2 minutes).
- **Daily Quota Error (`web/src/components/ApplicationDetailView.tsx`):** `429 daily_quota_reached` renders a clear daily-quota message without triggering a per-minute `Retry-After` countdown.
- **Admin Monitoring (`web/src/components/AdminAuditView.tsx`):** Adds `/admin/metrics` (per-process latency table, 429 count, uptime, resident memory) and `/admin/drift` (PSI drift table with `OK`/`Watch`/`Alert` badges, `sample_size`, and the mandatory demo caveat). `/admin/metrics` and `/admin/drift` are allow-listed in `matchBffRoute`.

---

## 10. P4 Design System, App Shell & Sign-in

- **Design Tokens & Typography:** `Inter` via `next/font/google`, CSS custom properties (`light` + automatic `prefers-color-scheme: dark` with zero JS toggle/flash) mapped in Tailwind v4 `@theme inline` (`web/src/app/globals.css`, [ui_redesign_brief.md](archive/ui_redesign_brief.md)).
- **UI Primitives (`web/src/components/ui/`, [ui_components.md](archive/ui_components.md)):** Upgraded with `class-variance-authority`, `tailwind-merge`, and Radix UI (`Dialog`, `DropdownMenu`, `Popover`, `Tooltip`, `VisuallyHidden`), including `BrandWordmark`, `PasswordInput` (Caps Lock hint), `ResponsiveTable`, `Stepper`, `Breadcrumbs`, `PageHeader`, `KeyValue`, `Stat`, and `Alert`.
- **App Shell & Sign-in:** Sticky header with `/config` environment badge, Radix `DropdownMenu` account menu, `<768px` Radix `Dialog` slide-in mobile drawer (`44px` targets, route-change auto-close), split `/login` layout, and shared `PasswordPolicyChecklist` with strength meter across `/account/password`, `/accept-invite`, and `/reset-password` ([ui_redesign_notes.md](archive/ui_redesign_notes.md)).

---

## 11. P5 Applications List, 4-Step Wizard & Document/Assistant

- **Applications List (`/applications`):** `PageHeader` with live total count, `"My queue"` quick filter, server-side `q`/`status`/`zone`/`sort` controls, pagination, `ResponsiveTable` (sticky desktop table + mobile cards), `Tooltip` absolute PKT timestamps, and scoring auto-refresh.
- **New Application (`/applications/new`):** 4-step `Stepper` (`Applicant`, `Loan`, `Employment & inputs`, `Review & create`), per-step `zod` validation, PKR display formatting, memory-only unsaved guard, `/config`-gated sample loader, and live `n of 205` model-input coverage counter.
- **Detail & Document/Assistant (`/applications/[id]`):** Sticky header + 5-stage workflow `Stepper`, `"What happens next"` & `KeyValue` Summary cards, `/config`-driven Document upload requirements + progress bar + full P2a error mapping, BFF-streamed `"Open document"` (`GET /applications/{id}/documents/{version}/file`), and 5-step Assistant progress panel.


---

## 12. P6 Review, Decision/Four-Eyes, Audit & Admin

- **Review & Decision (`ReviewTabPanel.tsx`, `DecisionPanel.tsx`):** Sticky summary header + section anchors (`Verification`, `Risk`, `Factors`, `Policy`, `Memo`), desktop 2-column layout (`Findings` left, sticky `DecisionPanel` right), mobile sticky bottom bar opening `DecisionPanel` in a Radix `Dialog` sheet, four-eyes `Stepper`, confirmation `Dialog`, and `Toast` with `audit_id`.
- **Audit & Admin (`AuditTabPanel.tsx`, `AdminAuditView.tsx`, `AdminMonitoringPanel.tsx`):** Category-filtered Audit timeline with whitelisted expandable details; tabbed `/admin` (`Overview`, lazy `Monitoring` with inline SVG latency/PSI bars, `Users`, and read-only `Settings` from `/config`).
