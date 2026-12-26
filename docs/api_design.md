# LendSense Day 19: FastAPI Service Design (`api/`)

> **PROTOTYPE WARNING — NO AUTHENTICATION / DO NOT DEPLOY:** This Day 19 service exposes the local underwriting prototype strictly on `127.0.0.1` without user login, RBAC, or rate limiting. Day 20 adds authentication, Postgres persistence/checkpointing, and rate limiting. All model scores and recommendations remain strictly advisory (`R-1.3`, `R-1.4`).

## 1. Running Locally (Single-Worker Requirement)

`CHECKPOINT_BACKEND` defaults to `sqlite` (`langgraph.checkpoint.sqlite.SqliteSaver` at `models/agent_checkpoints.sqlite`), which is safe **only inside a single worker process**. Always **run with `--workers 1`** (startup refuses to start if `WEB_CONCURRENCY > 1` or `UVICORN_WORKERS > 1` under `sqlite`, and `CHECKPOINT_BACKEND=postgres` raises `NotImplementedError` until Day 20):

```powershell
# Start the local FastAPI service (single worker, localhost only)
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1

# Export OpenAPI schema to reports/openapi.json (no external calls)
.\.venv\Scripts\python.exe -m api.export_openapi

# Run the live end-to-end smoke script (starts uvicorn on a free 127.0.0.1 port)
.\.venv\Scripts\python.exe -m api.smoke
```

App factory usage for custom settings or test dependency injection:
`api.main.create_app(settings=..., services=ServiceOverrides(...))` (module-level `api.main:app` calls `create_app()`).

## 2. Endpoints & Error Contract

Every error returns the canonical `ErrorResponse` (`{"error": {"code", "message", "details", "request_id"}}`) and echoes a sanitized `X-Request-ID` header without stack traces, filesystem paths, SQL, or secrets.

| Method & Path | Request | Success Response | Error Codes |
|---|---|---|---|
| `GET /health` | None | `200` `HealthResponse` (`status: ok\|degraded`, `model_loaded`, `artifacts_verified`, `policy_version`, model labels; no secrets/paths) | `500`, `503` |
| `POST /applications` | `ApplicationCreate` (`extra="forbid"`, whitelisted `model_inputs`, sanitized strings) | `201` `ApplicationDetail` (`APP-<8 hex>`, `status="received"`) | `422 validation_error`, `500` |
| `GET /applications` | Query: `status?`, `limit` (`1..100`), `offset` (`>=0`) | `200` `ApplicationListResponse` (stable `created_at DESC, seq DESC` order) | `422 validation_error`, `500` |
| `GET /applications/{id}` | Path `application_id` | `200` `ApplicationDetail` (latest doc, active score, latest decision) | `404 not_found`, `500` |
| `POST /applications/{id}/documents` | Multipart `file` (`.pdf`) | `201` `DocumentMetadata` (versioned, SHA-256; invalidates prior score) | `404`, `409 invalid_state`, `413 payload_too_large`, `415 unsupported_media_type`, `422 demo_document_rejected` |
| `POST /applications/{id}/score` | Query `force` (`false` default) | `200` `ScoreResult` (`X-Cache: hit\|miss`; exact unmodified model probabilities) | `404`, `409 conflict\|invalid_state`, `503 service_unavailable`, `504 timeout` |
| `GET /applications/{id}/review` | Path `application_id` | `200` `ReviewPacket` (persisted score + pending interrupt payload + allowed actions) | `404`, `409 invalid_state` |
| `POST /applications/{id}/decision` | `DecisionRequest` (`action`, `reason`, deprecated `officer_id`) | `200` `DecisionResult` (`audit_id` reference, updated status) | `404`, `409 invalid_state`, `422 decision_refused\|validation_error` |

## 3. Application Status Machine

```mermaid
stateDiagram-v2
    [*] --> received : POST /applications
    received --> document_uploaded : POST /documents (v1)
    document_uploaded --> document_uploaded : POST /documents (vN+1)
    document_uploaded --> scoring : POST /score (atomic claim)
    scoring --> document_uploaded : timeout / error release
    scoring --> pending_review : graph reaches human_approval interrupt
    pending_review --> scoring : POST /score?force=true
    pending_review --> document_uploaded : POST /documents (invalidates score)
    pending_review --> awaiting_second_review : POST /decision (requires_second_review=true)
    pending_review --> decided : POST /decision (approve | decline)
    pending_review --> documents_requested : POST /decision (request_documents)
    pending_review --> escalated : POST /decision (escalate)
    awaiting_second_review --> decided : POST /decision (2nd officer approve | decline)
    awaiting_second_review --> documents_requested : POST /decision (2nd officer request_documents)
    awaiting_second_review --> escalated : POST /decision (2nd officer escalate)
    documents_requested --> document_uploaded : POST /documents (resubmission)
    decided --> [*]
    escalated --> [*]
```

Invalid transitions raise `409 invalid_state` containing `current_status`, `attempted_status`, and `allowed_next_states` in `error.details`.

## 4. Startup Verification, Pooling & Runtime Isolation

- **Import Closure (A1):** `api/` imports inference helpers strictly from `agent/inference.py` and `agent/*` (plus `src/extract.py`, `src/llm.py`, `src/policy_docs.py`, `src/policy_store.py`, `src/rag.py`). Heavy training/plotting modules (`torch`, `mlflow`, `optuna`, `matplotlib`, `pyarrow`, `jupyter`, `nbformat`) are never imported.
- **Frozen Artifact Verification (`api/deps.py`):** Startup verifies SHA-256 digests of `xgb_final.json`, `final_model_meta.json`, `calibrator_isotonic.joblib`, `policy_thresholds.json`, `categories.json`, and all entries in `models/frozen_hashes.json` (read-only), then loads the XGBoost booster, calibrator, policy rules, TF-IDF index, and compiled LangGraph graph once. Missing or tampered artifacts abort startup unless `ALLOW_DEGRADED=1` (in which case `/health` reports `degraded` and `/score` returns `503 service_unavailable`).
- **Neon Postgres Pooling (`api/db.py`, A2):** When `DATABASE_URL` is present and no test store is injected, lifespan opens a `psycopg_pool.ConnectionPool(min_size=1, max_size=4, max_idle=180.0, max_lifetime=1800.0)` with `configure=register_vector`, closes it on shutdown, and injects `PooledPolicyStore(PostgresPolicyStore)` overriding only `_connect()` plus one automatic retry on closed-connection errors without logging credentials.

## 5. Demo-Mode Upload Rules & Path Guard (`DEMO_MODE=true`)

1. Stream-bounded read rejects payloads `> MAX_UPLOAD_BYTES` (`2 MB`) with `413 payload_too_large`; empty bodies return `422 demo_document_rejected`.
2. Non-PDF `Content-Type`, missing `%PDF-` magic bytes, or corrupt PDFs return `415 unsupported_media_type`.
3. `pypdf` verifies `1 <= page_count <= 3` and exact presence of `"SYNTHETIC DOCUMENT - DEMO ONLY"` in extracted text (`422 demo_document_rejected`), preventing non-synthetic files from reaching any LLM.
4. Files are stored under `<UPLOAD_DIR>/<uuid4>.pdf` (default `api_uploads/`, git-ignored); client filenames are sanitized and stored only as metadata.
5. At startup, `src.extract.register_allowed_slip_dir(settings.upload_dir)` registers `UPLOAD_DIR` **only** when `DEMO_MODE=true`, while `data/`, `models/`, repo-root ancestors, traversal, and symlink escapes remain blocked.

## 6. Concurrency, Timeout & Degraded Execution

- `POST /applications/{id}/score` atomically claims `status -> 'scoring'` (`409 conflict` on concurrent races), runs the graph inside `asyncio.Semaphore(MAX_CONCURRENT_SCORING)` (default `2`) via `asyncio.to_thread` bounded by `SCORE_TIMEOUT_SECONDS` (default `120 s`), and releases the claim on timeout (`504 timeout`) or unexpected failure.
- Identical `(document_sha256, policy_version, model_hash)` in `pending_review` returns the persisted result with `X-Cache: hit` unless `force=true`.
- LLM failures inside `extract`, `policy`, or `memo` degrade inside the LangGraph agent (`needs_review` / TF-IDF / template memo fallback) and record sanitized diagnostics in `ScoreResult.errors`. The API never alters model probabilities and passes the 4 documented `v1.1` policy behaviors through unchanged.

## 7. Deliberately Deferred to Day 20 & Known Limitations (Historical Day 19 Note)

- **Deferred from Day 19:** User authentication / JWT, `429` rate limiting, `PostgresRepository`, and `PostgresSaver` (implemented in Day 20 below).
- **Single-process SQLite mode:** When running locally with `CHECKPOINT_BACKEND=sqlite`, always pass `--workers 1` (`WEB_CONCURRENCY` / `UVICORN_WORKERS <= 1` is enforced at startup).

---

## 8. Day 20 Updates: Postgres Persistence, JWT Auth, RBAC, Rate Limiting & Tamper-Evident Audit

### 8.1 Persistence & Ephemeral-Disk Architecture
- **`PostgresRepository` (`api/repository.py`) & SQL Migrations (`api/migrations/001_init.sql`):** Stores officers, revoked JWTs, applications, PDF bytes (`bytea`), score results, decisions, and SHA-256 hash-chained audit logs inside `DB_SCHEMA` (default `app`, strictly never `public`). State transitions and `/score` claiming use `SELECT ... FOR UPDATE` transactions. See [db_schema.md](db_schema.md).
- **`SchemaPostgresSaver` (`api/db.py`):** Isolates LangGraph checkpoints inside `DB_SCHEMA` via schema-qualified checkpoint SQL (avoiding session `SET search_path` issues under Neon PgBouncer transaction pooling), making `CHECKPOINT_BACKEND=postgres` the default when `DATABASE_URL` is set. Multi-worker deployments (`WEB_CONCURRENCY > 1`) are allowed under `postgres`, with a startup warning that sliding-window rate limits and `MAX_CONCURRENT_SCORING` remain per-process.
- **Ephemeral Uploads (`api/storage.py`):** Uploaded PDFs live as Postgres `bytea` and are materialized transiently to UUID filenames under registered `UPLOAD_DIR` via `temp_slip_file()` only during scoring (`finally` unlinks the file; startup sweeps any stale `.pdf` leftovers).

### 8.2 Additional Endpoints & Schema Changes (Day 20)

| Method & Path | Auth / Role | Purpose | Key Status Codes |
|---|---|---|---|
| `POST /auth/login` | Public (IP + lockout gated) | Exchange username/password for HS256 Bearer JWT (`expires_in`, `officer_id`, `role`) | `200`, `401`, `422`, `429` (`Retry-After`) |
| `GET /auth/me` | Any active JWT | Return current authenticated officer identity | `200`, `401` |
| `POST /auth/logout` | Any active JWT | Revoke current JWT `jti` in `revoked_tokens` and in-memory cache | `200`, `401` |
| `GET /applications/{id}/audit` | `officer` / `senior_officer` | Return tamper-evident audit events scoped to `application_id` | `200`, `401`, `403`, `404` |
| `GET /admin/audit/verify` | `admin` only | Verify full `audit_log` SHA-256 chain integrity (returns status/broken `seq`, never raw entries) | `200`, `401`, `403` |

- **Removed Body Spoofing Vector:** `DecisionRequest` (`api/schemas.py`) removed `officer_id` (`extra="forbid"` rejects any caller-supplied `officer_id` with `422 validation_error`). Both first and second reviewer identities come strictly from the verified Bearer JWT `sub`.
- **RBAC Enforcement:** Policy-derived role matrix (`policy/lending_policy.md` Sections 8 & 10) enforced centrally in `require_underwriter`, `require_admin`, and `authorize_decision_submission` (`403 forbidden` on role violations). See [security_design.md](security_design.md).
- **Security Headers & Docs Toggle:** Middleware adds `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/auth/*`, `/applications/*/review`, and `/admin/*`. `/docs`, `/redoc`, and `/openapi.json` are served only when `DOCS_ENABLED=true`.
- **Management CLI (`python -m api.manage`):** Provides `migrate`, `create-officer`, `list-officers`, `deactivate-officer`, `reset-password`, `verify-audit`, and `purge-demo-data --yes-i-am-sure` (`DEMO_MODE=true` required), with `--schema` / `DB_SCHEMA` support and `getpass` password prompts.

---

## 9. Day 21 API Additions (A1–A3)

### 9.1 Asynchronous Scoring (`POST /applications/{application_id}/score?wait=false`) & Stale-Claim Recovery (A1)

- `POST /applications/{id}/score` accepts an optional boolean query parameter `wait` (default `true`, preserving synchronous `200 ScoreResult` behavior).
- When `wait=false`:
  - Cache hits (`pending_review` matching `document_sha256`, `policy_version`, `model_hash`, with `force=false`) still return `200` synchronously with `X-Cache: hit`.
  - Otherwise, the handler runs the exact same rate-limit (`rate_limit_score_per_min`), artifact-health, and atomic `claim_for_scoring` checks, spawns a background `asyncio` task constrained by `scoring_semaphore` (`MAX_CONCURRENT_SCORING`) and `score_timeout_seconds` (`SCORE_TIMEOUT_SECONDS`), and immediately responds **`202 Accepted`** with `ScoreAcceptedResponse { application_id, status: "scoring" }`.
- **Failure Recovery & `last_score_error`:** Background timeouts (`scoring_timeout`), LLM auth errors (`llm_auth_error`), cancellations (`scoring_cancelled`), or unexpected graph errors (`scoring_failed`) release the application back to `document_uploaded` and append an audit event carrying a short safe error code (never secrets, paths, or traces). `GET /applications/{id}` exposes `last_score_error` (derived from `audit_log` while `status == "document_uploaded"`, requiring no schema migration on `app`).
- **Stale-Claim Recovery (`SCORE_STALE_MINUTES`, default `10`):** At startup (lifespan boot) and periodically via a background reaper task, applications stuck in `"scoring"` longer than `SCORE_STALE_MINUTES` are reset to `document_uploaded` with an audit event (`score_stale_recovered`) so interrupted worker processes cannot strand applications.

```mermaid
sequenceDiagram
    participant UI as "Officer Browser"
    participant BFF as "Next.js BFF"
    participant API as "FastAPI API"
    participant DB as "Postgres / MemoryRepo"
    participant Agent as "LangGraph Worker"

    UI->>BFF: "POST /api/bff/applications/{id}/score?wait=false"
    BFF->>API: "POST /applications/{id}/score?wait=false (Bearer JWT)"
    API->>DB: "SELECT ... FOR UPDATE claim_for_scoring -> scoring"
    DB-->>API: "Claimed"
    API-->>Agent: "Create background task under scoring_semaphore"
    API-->>BFF: "202 {application_id, status: scoring}"
    BFF-->>UI: "202 Accepted"
    loop Every 2s (paused when hidden, max 3m)
        UI->>BFF: "GET /api/bff/applications/{id}"
        BFF->>API: "GET /applications/{id}"
        API-->>BFF: "200 {status: scoring | pending_review | document_uploaded, last_score_error}"
        BFF-->>UI: "200 Detail payload"
    end
    alt Scoring succeeds
        Agent->>DB: "Persist score_result + transition to pending_review"
    else Timeout / error / crash
        Agent->>DB: "Reset to document_uploaded + audit error code (or stale-claim reaper after SCORE_STALE_MINUTES)"
    end
```

### 9.2 Enriched Application List Fields (A2)

- `GET /applications` items (`ApplicationSummary`) now include backward-compatible summary columns alongside `application_id`, `status`, applicant summary, and `created_at`:
  - `updated_at` (`datetime`)
  - `latest_document_version` (`int | null`)
  - `latest_zone` (`"low" | "medium" | "high" | null`)
  - `latest_recommendation` (`string | null`)
  - `requires_second_review` (`bool | null`)
- Both `InMemoryRepository`, `SqliteRepository`, and `PostgresRepository` populate these fields in a single list query (left lateral / subquery joins in Postgres) so the `/applications` table needs zero `N+1` follow-up requests.

### 9.3 Policy Rules Read-Only Endpoints (A3)

| Method & Path | Auth / Role | Purpose | Key Status Codes |
|---|---|---|---|
| `GET /policy/rules` | Any valid JWT (`officer`, `senior_officer`, `admin`) | Return all `56` parsed rules from `policy/lending_policy.md`, `policy_version`, and loaded display thresholds (`t_low_percent: 13.2`, `t_high_percent: 29.0`) | `200`, `401`, `429` |
| `GET /policy/rules/{rule_id}` | Any valid JWT (`officer`, `senior_officer`, `admin`) | Return a single cached rule matching strict pattern `^R-\d{1,2}\.\d{1,2}$` | `200`, `401`, `404` (`not_found`), `422` (`validation_error`), `429` |

- Rules are parsed once at application startup (`src/policy_docs.parse_rules`) and cached in memory (`AppServices`), requiring **zero database access** and keeping `public.policy_rules` strictly untouched.
- `reports/openapi.json` has been regenerated (`python -m api.export_openapi`) to include `wait`, `ScoreAcceptedResponse`, `last_score_error`, enriched `ApplicationSummary`, and the `/policy/rules` schemas.

---

## 10. Day 22 API Changes (smallest additive set)

### 10.1 Local dev launcher (`python -m api.dev`)

`api/dev.py` loads the project `.env`, validates settings with the same startup validation as the app (`JWT_SECRET` ≥ 32 characters, backend/worker guards), and runs uvicorn on `127.0.0.1:8000` with one worker. With `DATABASE_URL` set it uses the Postgres repository and checkpointer. It prints only non-secret settings (backend names, demo mode, docs enabled) and exits non-zero with a clear message if `JWT_SECRET` is missing or short. Options: `--port`, `--check` (validate and print the summary without starting uvicorn). Test: `test_day22_dev_launcher_validation_and_no_secrets_printed`.

### 10.2 Review packet fields (`ScoreResult`, `ReviewPacket`)

The Review tab needed one row per check with a status and rule IDs, and a reason per applied rule. Neither was in the packet in a renderable, injection-safe form, so two **optional, backward-compatible** fields were added:

| Field | Type | Content |
|---|---|---|
| `verification_checks` | `list[VerificationCheckItem]` or null | One item per document/eligibility check (check name, status pass/attention/blocking, severity label, safe detail text, rule IDs). For injection quarantine the detail is always "Document contained instruction-like text and was quarantined."; no raw or injected document text is included. |
| `rule_reasons` | `dict[str, str]` or null | The agent's deterministic reason per applied rule ID (sanitized). |

Both are derived from the graph output already persisted; the risk probability fields are untouched. `reports/openapi.json` and `web/src/lib/api-types.generated.ts` were regenerated. Test: `test_day22_review_packet_verification_checks_and_rule_reasons`. Authentication, roles, rate limits and the audit log are unchanged (`api/security.py` was not modified).

---

## 11. Day 23: `MODEL_DIR` Support & Manifest Verification

- `api/config.py` adds optional `MODEL_DIR` (`Settings.model_dir`). When `MODEL_DIR` is **unset**, behaviour is unchanged (`models/` and `models/frozen_hashes.json`).
- When `MODEL_DIR` is **set** (e.g., `MODEL_DIR=/app/artifacts` in Docker / Render), the five inference files (`xgb_final.json`, `final_model_meta.json`, `calibrator_isotonic.joblib`, `policy_thresholds.json`, `categories.json`) load from `MODEL_DIR`, and startup verification (`verify_frozen_artifacts`) checks their SHA-256 digests against `MODEL_DIR/manifest.json` instead of `models/frozen_hashes.json` (failing fast unless `ALLOW_DEGRADED=1`).
- `agent/inference.py` exposes `resolve_model_dir()` and `get_model_artifact_path()` as a single resolution helper.
- Verified in `tests/test_day23_packaging_and_guards.py`: `artifacts/` produces bit-identical raw/calibrated probabilities and zones to `models/` across 3 fictional demo applicants, and tampered or missing files in `MODEL_DIR` are rejected.

---

## Day 24 Deployment & Monitoring Additions

- **Private Artifact Fetch (`api/artifacts_fetch.py`):** Supports `ARTIFACTS_SOURCE=github_release` (`ARTIFACTS_GITHUB_REPO`, `ARTIFACTS_RELEASE_TAG`, `ARTIFACTS_GITHUB_TOKEN`, `ARTIFACTS_DIR`, `ARTIFACTS_MAX_BYTES`), verifying downloaded weights against the committed `artifacts/manifest.json`. `drift_reference.json` is optional (its absence only disables PSI drift scoring cleanly).
- **Gateway Auth & Visitor IP (`api/errors.py`, `api/ratelimit.py`):** `REQUIRE_GATEWAY_KEY=true` enforces `X-Gateway-Key` on all routes except `GET /health` (`403 gateway_required`); `X-Client-IP` is trusted for rate-limit buckets only when `X-Gateway-Key` is valid.
- **Daily Scoring Cap (`DAILY_SCORE_LIMIT`, default `100`):** Atomic UTC day counter in `daily_usage`; returns `429 daily_quota_reached` when exhausted (cached `X-Cache: hit` responses remain exempt).
- **Admin Monitoring Endpoints (admin role only):**
  - `GET /admin/metrics`: per-process ring buffer (last `2000` non-`/health` requests) returning route-template `count`, `error_rate`, `p50_ms`/`p95_ms`/`p99_ms`, `rate_limited_429_count`, `resident_memory_mb` (Linux `/proc/self/status`), and `score_run` node/total timing percentiles.
  - `GET /admin/drift`: computes Population Stability Index (PSI) across `15` mapped numeric inputs + `calibrated_probability` against `drift_reference.json` using Policy `R-11.1` (`watch >= 0.10`, `alert >= 0.25`) with `DRIFT_MIN_SAMPLES` (default `20`).
- **Offline Drift CLI (`python -m api.manage drift-report`):** Evaluates `100` demo applicants from `demo/applications.json` and writes `reports/drift_demo.md`.

---

## P1 Email Auth & Password Lifecycle Endpoints

- `POST /auth/login`: Accepts `{email, password}` (`extra="forbid"`, `username` removed -> `422`). Returns `LoginResponse` with `email`, `full_name`, `role`, `must_change_password`.
- `GET /auth/password-policy`: Public endpoint returning `{min_length, max_length, require_uppercase, require_special, denylist_enabled, special_chars}` matching `web/src/lib/password-policy.ts`.
- `GET /auth/me`: Returns `OfficerProfile` (`officer_id`, `email`, `full_name`, `role`, `active`, `must_change_password`, `last_login_at`, `password_changed_at`).
- `POST /auth/change-password`: Authenticated; verifies `current_password`, enforces `PasswordPolicyConfig` on `new_password` (422 with machine code on failure), updates `password_changed_at`, revokes the current JWT `jti`, and appends `password_changed` to `audit_log`.
- **CLI (`python -m api.manage`):** `create-officer --email --full-name --role`, `set-officer-email --officer-id --email`, `reset-password --email`, `deactivate-officer --email`, `list-officers` (emails/roles, no hashes).

---

## P2a Public Config & Hardened Document Upload

- `GET /config` (public, no secrets): Returns `deployment_mode`, `demo_mode`, `samples_enabled`, `max_upload_bytes`, `max_pdf_pages`, `min_pdf_text_chars`, `password_policy`, `product_name`, `product_version`. Proxied via `GET /api/bff/config`.
- `POST /applications/{id}/documents`: Enforces mode-aware limits (`2 MB`/`3 pages` in `demo`, `5 MB`/`10 pages` in `production`), rejects `document_encrypted`, `document_active_content`, `document_too_many_pages`, `document_no_text`, `document_quota_exceeded`, `document_scan_rejected`, and `demo_document_rejected` (in `demo` mode only), and deduplicates identical SHA-256 uploads within an application.

---

## P3 Staff Onboarding & Password Recovery

- `GET /admin/users`, `POST /admin/users` (`admin` only): Lists staff accounts (`officer_id`, `email`, `full_name`, `role`, `status`, `active`, `invited_at`, `last_login_at`, `created_at`) and invites new staff (`status="invited"` + 72-hour single-use token emailed via `EmailSender`; response never includes the token).
- `POST /admin/users/{id}/resend-invite`, `POST /admin/users/{id}/deactivate`, `POST /admin/users/{id}/reactivate`, `PATCH /admin/users/{id}/role` (`admin` only): Audited lifecycle controls; blocks self-deactivation and deactivation/demotion of the last active `admin`.
- `POST /auth/accept-invite`, `POST /auth/forgot-password`, `POST /auth/reset-password` (public via `X-Gateway-Key` + `X-Client-IP` + BFF CSRF): Single-use 32-byte urlsafe tokens hashed with SHA-256 (`72 h` invite, `60 min` reset). `/auth/forgot-password` is enumeration-safe (always `200` with identical message and constant-work timing padding) and rate-limited per IP and per normalized email. `/auth/reset-password` revokes prior active JWT sessions via `password_changed_at`.

---

## P5 Application List Filters & Document File Streaming

- `GET /applications`: Added optional query parameters `my_queue` (`true` filters `pending_review` for `officer` and `awaiting_second_review` + `escalated` for `senior_officer`), `q` (case-insensitive substring match against `full_name`, `client_reference`, and `application_id`), `zone` (`low`, `medium`, `high`, `unavailable`), and `sort` (`updated` default or `amount` descending). Allow-listed in `web/src/lib/bff-security.ts`.
- `GET /applications/{application_id}/documents/{version}/file`: Authenticated (`officer` / `senior_officer`, `admin` returns `403`), enforces `VISIBILITY_SCOPE` (`404` out of scope), decrypts server-side when P2b AES-256-GCM encryption is enabled, logs a `document_viewed` audit event, and streams the PDF with `Content-Type: application/pdf`, `Content-Disposition: inline`, `X-Content-Type-Options: nosniff`, `Content-Security-Policy: sandbox`, and `Cache-Control: no-store`. Proxied via `GET /api/bff/applications/{id}/documents/{version}/file` using `fetchUpstreamStream` without JSON/buffer re-encoding.
