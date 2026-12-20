# LendSense Officer Web UI (`web/`)

Next.js 16 (App Router, React 19, TypeScript `strict`, Tailwind CSS v4) frontend and Backend-for-Frontend (BFF) proxy for the LendSense AI underwriting assistant (Day 21 — Part 1).

> **Demo Disclaimer:** Portfolio demo using synthetic applicants (`web/public/demo/samples.json`) and fictional documents (`web/public/demo/slips/`) only. Assistant risk scores and policy citations are strictly advisory; authenticated human officers hold final decision authority.

---

## Prerequisites

- **Node.js `>= 20.9`** (verified with `v24.11.1` / `npm 11.6.2`)
- **Running LendSense FastAPI backend** (default local origin `http://127.0.0.1:8000`; see root `README.md`)

---

## Environment Variables (`web/.env.example`)

Copy `web/.env.example` to `web/.env.local` (never commit `.env*.local`):

| Variable | Scope | Default | Purpose |
|---|---|---|---|
| `API_BASE_URL` | Server-only (BFF / SSR) | `http://127.0.0.1:8000` | Upstream FastAPI origin targeted by Next.js Route Handlers and server components. **Never** use a `NEXT_PUBLIC_*` variable for backend URLs or secrets. |

---

## Install & OpenAPI Type Generation

```bash
cd web
npm ci
npm run gen:api   # Regenerates src/lib/api-types.generated.ts from ../reports/openapi.json
```

Dependencies are exact-pinned in `package.json` and `package-lock.json` (`next`, `react`, `react-dom`, `zod`, `clsx`, `lucide-react` at runtime; `typescript`, `@types/*`, `eslint`, `eslint-config-next`, `tailwindcss`, `@tailwindcss/postcss`, `vitest`, `@vitejs/plugin-react`, `jsdom`, `@testing-library/*`, `msw`, `axe-core`, `openapi-typescript` for dev/test).

---

## Commands

| Script | Command | Purpose |
|---|---|---|
| Dev server | `npm run dev` | Starts Next.js on `http://127.0.0.1:3000` |
| Production build | `npm run build` | Builds optimized `.next/` production bundle |
| Production server | `npm run start` | Serves built `.next/` app on `http://127.0.0.1:3000` |
| Linter | `npm run lint` | Runs `eslint .` (`eslint-config-next`) |
| Typecheck | `npm run typecheck` | Runs `tsc --noEmit` in strict mode |
| Offline unit/UI tests | `npm test` | Runs Vitest + Testing Library + MSW + axe-core (`vitest run`) |
| Security audit | `npm audit` | Checks npm dependency tree vulnerabilities |
| Browser E2E (Day 22) | `npm run e2e` | Playwright (Chromium) against the real stack on a temporary schema (see below) |

---

## Security & Session Architecture (Summary)

- **Cookie-only JWT custody:** `POST /api/auth/login` stores the API JWT inside an `HttpOnly`, `SameSite=Strict`, `Path=/` (`Secure` in `NODE_ENV=production`) cookie (`lendsense_session`) with `Max-Age` bounded by token expiry. Client JavaScript never sees the JWT and never reads/writes `localStorage` or `sessionStorage`.
- **Allow-listed BFF (`/api/bff/[...path]`):** Forwards only approved method + path pairs to `API_BASE_URL` (returning `404` for everything else), strips hop-by-hop and incoming `cookie` headers, propagates sanitized `X-Request-ID`, preserves `Retry-After` on `429`, caps multipart uploads at `2 MB` (`413`), and parses JSON payloads with strict Zod schemas.
- **CSRF protection:** State-changing BFF routes require `X-Requested-With: lendsense-web` and a same-origin `Origin` / `Sec-Fetch-Site` check (`403 csrf_rejected` on mismatch).
- **Security headers & CSP:** `src/proxy.ts` issues a per-request CSP nonce (`default-src 'self'; script-src 'self' 'nonce-<nonce>' ...; frame-ancestors 'none'; object-src 'none'; base-uri 'self'; form-action 'self'`), `no-store` cache directives on `/api/*` and authenticated pages, plus `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, and `Permissions-Policy`.

---

## Local Run (Two Terminals)

1. **Terminal 1 — API** (repo root, uses the root `.env`; requires `JWT_SECRET` of at least 32 characters):

   ```powershell
   .\.venv\Scripts\python.exe -m api.dev           # 127.0.0.1:8000, single worker
   .\.venv\Scripts\python.exe -m api.dev --check   # validate settings only, then exit
   ```

   The launcher loads `.env`, validates settings exactly like the app, uses the Postgres repository/checkpointer when `DATABASE_URL` is set, and prints only non-secret settings (backend names, demo mode, docs enabled). It exits with a clear message if `JWT_SECRET` is missing or too short.

2. **Terminal 2 — web** (`web/.env.local` contains `API_BASE_URL=http://127.0.0.1:8000`):

   ```powershell
   cd web
   npm run dev        # http://127.0.0.1:3000
   ```

3. **Logging in:** use an officer account you created with the CLI (`python -m api.manage create-officer --username <name> --role officer|senior_officer|admin`; the password is prompted via `getpass`). Officers and senior officers land on `/applications`; admins land on `/admin`.

---

## Browser E2E (`npm run e2e`)

`scripts/e2e.mjs` runs `scripts/e2e_stack.py` with the repo `.venv`. No Playwright browser download is needed when Microsoft Edge or Google Chrome is installed locally: set `E2E_BROWSER_CHANNEL` (`msedge` default, `chrome` fallback). The harness:

1. Verifies that the chosen `E2E_BROWSER_CHANNEL` executable exists locally before touching the database.
2. Creates a temporary schema `smoke_<uuid>`, runs migrations, and creates temporary officers (officer, officer2, senior1, senior2, admin, plus a throwaway lockout account) with random passwords that are never printed or written to disk; Playwright receives them only through child-process environment variables.
3. Starts the API (single worker, Postgres repository + checkpointer, `DEMO_MODE=true`, `DOCS_ENABLED=false`) and the production web build, waits for both, runs `e2e/e1..e4*.spec.ts`, then always stops both processes and drops the schema.

Traces, videos, and automatic screenshots are disabled (`off`) so typed passwords are never recorded. Screenshots for the report are written via explicit `shot()` calls to `../reports/ui/` with `input[type="password"]` masked.

---

## Scope

- **Day 21:** `/login`, `/applications` (list, filter, pagination, scoring auto-refresh), `/applications/new` (Zod/OpenAPI-synced form + 6 fictional samples with byte-identical PDF downloads), `/applications/[id]` Summary & Document/Async Scoring tabs (`wait=false` -> `202` -> 2s visibility-aware polling + error recovery), and `ServerWaking` cold-start UX.
- **Day 22:** Review tab (recommendation, risk bar, verification table, top-5 factors, policy citations with rule dialog, memo, decision panel with the four-eyes flow), Audit timeline tab (also feeds the Summary timeline and Document version history), `/admin` audit-chain verification, print stylesheet for the Review tab, and the Playwright E2E harness and specs.
