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
