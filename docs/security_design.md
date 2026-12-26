# LendSense Day 20 Security Design & Threat Model

## 1. Protected Assets

1. **Infrastructure & API Secrets:** `DATABASE_URL`, `GEMINI_API_KEY`, and `JWT_SECRET` (`>= 32` chars enforced at startup).
2. **Officer Credentials & Sessions:** Scrypt password hashes in `{DB_SCHEMA}.officers`, active HS256 bearer JWTs, and Postgres `revoked_tokens` (`jti`) records.
3. **Frozen Underwriting Models & Policy:** `models/xgb_final.json`, `models/calibrator_isotonic.joblib`, `models/policy_thresholds.json`, `models/final_model_meta.json`, `models/categories.json`, `policy/lending_policy.md`, and `public.policy_rules`. Model risk probabilities are never modified by API code.
4. **Application & Audit Integrity:** Applicant intake payloads, synthetic salary-slip PDFs (`bytea`), scoring outputs, officer decisions, and the SHA-256 hash-chained `audit_log`.

---

## 2. Threat Model & Implemented Controls

| Threat | Vector | Implemented Control |
|---|---|---|
| **Brute-force / password guessing** | Repeated `/auth/login` attempts | Per-IP login sliding window (`RATE_LIMIT_LOGIN_PER_MIN=5/min`, `429 Retry-After`) plus DB-backed account lockout (`locked_until = now + 15m` after `5` consecutive failures, persisting across restarts and returning `429` even for subsequent valid passwords). Generic `Invalid username or password.` errors prevent credential probing. |
| **Credential stuffing / user enumeration** | Timing differences or distinct errors on unknown usernames | `dummy_password_verify()` executes an identical `hashlib.scrypt(N=2**14, r=8, p=1, dklen=32)` computation when a username does not exist, paired with constant-time `hmac.compare_digest()` and identical HTTP `401` responses. Passwords (`12..128` chars) are accepted only interactively via `getpass` in CLI tools. |
| **Token theft & replay** | Reuse after logout or stale long-lived JWTs | Short `JWT_TTL_MINUTES=30` default; `POST /auth/logout` stores `jti` in Postgres `revoked_tokens` (+ bounded LRU `RevocationCache`); tokens accepted exclusively via `Authorization: Bearer` header (never query params or cookies); expired rows purged at startup and on logout. |
| **JWT algorithm confusion & claim forgery** | `alg="none"`, key confusion (`HS512`/RS256), or cross-service token replay | `jwt.decode(..., algorithms=["HS256"], issuer="lendsense-api", audience="lendsense-officers", leeway=5)` strictly pins `HS256` and requires `sub`, `role`, `jti`, `iat`, `exp`, `iss`, `aud`. Startup refuses any `JWT_SECRET` shorter than `32` chars. |
| **Privilege escalation & spoofed reviewer identity** | Admin deciding loans, junior officer approving escalations/four-eyes, or spoofing `officer_id` in request body | `officer_id` removed from `DecisionRequest` (`extra="forbid"` rejects unexpected fields with `422`). Caller identity comes strictly from verified JWT `sub` paired with an active DB `officers` lookup. Role checks live centrally in `require_underwriter`, `require_admin`, and `authorize_decision_submission`. |
| **Prompt / parser / filesystem injection via PDFs** | Non-PDF payloads, oversized files, traversal filenames, non-synthetic slips, slip text prompt injection | `DEMO_MODE=true` checks magic bytes `%PDF-`, `<= 2 MB`, `pypdf` parseability `1..3` pages, and exact marker `"SYNTHETIC DOCUMENT - DEMO ONLY"` before storing bytes or invoking any LLM. Disk materialization uses UUID filenames in registered `UPLOAD_DIR` (`register_allowed_slip_dir`, blocking `data/`, `models/`, `..`, symlinks) inside `temp_slip_file()` (`finally` unlink). Policy rules `R-4.8` / `R-10.2` quarantine detected prompt injections. |
| **Denial of service & LLM quota exhaustion** | Request flooding or concurrent `/score` bursts | Bounded sliding-window rate limits per client IP and per officer (`429 rate_limited` + `Retry-After`), `MAX_CONCURRENT_SCORING=2` `asyncio.Semaphore`, and `SCORE_TIMEOUT_SECONDS=120` with claim release on timeout/error. |
| **Secret & PII log leakage** | Secrets or Bearer JWTs in logs, tracebacks, or error JSON | Secret redaction strips `DATABASE_URL` components, `JWT_SECRET`, Google API keys, and `Bearer ...` tokens; error responses never emit stack traces, paths, SQL, or secrets (`ErrorResponse`); request-ID middleware logs structured metadata JSON (`request_id`, `method`, `path`, `status`, `latency_ms`) without bodies/headers; `/health` omits paths and secrets; `DOCS_ENABLED=false` disables `/docs`, `/redoc`, `/openapi.json`. |
| **SQL injection** | Malicious JSON parameters or schema names | Parameterized `psycopg` queries (`%s`) everywhere; strict regex allowlists on SQL schema identifiers (`^[A-Za-z_][A-Za-z0-9_]{0,62}$`, rejecting `public` and `pg_*`). |
| **CSRF (Cross-Site Request Forgery)** | Malicious cross-site form/fetch submitting cookies | No session cookies are issued or read; authentication relies exclusively on `Authorization: Bearer` headers, `CORS_ORIGINS` rejects wildcard `*`, and `allow_credentials=False`. |
| **XSS note for future frontend UI** | Script injection inside applicant names, reasons, flags, or LLM memos | API sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/auth/*`, `/applications/*/review`, and `/admin/*`. **Any future web UI must treat all applicant fields, extracted slip text, `memo_text`, and decision reasons as untrusted text**, escape output via framework text bindings (never `dangerouslySetInnerHTML` / raw HTML injection), and enforce a strict Content-Security-Policy (no inline scripts). |

---

## 3. Client IP Extraction & `TRUST_PROXY` Rationale

`extract_client_ip(request, trust_proxy=...)` in `api/ratelimit.py` controls how unauthenticated/login buckets key clients:

- **`TRUST_PROXY=false` (default):** Ignores `X-Forwarded-For` completely and uses `request.client.host`. Clients cannot bypass per-IP rate limits by sending spoofed `X-Forwarded-For` headers.
- **`TRUST_PROXY=true` (behind a managed single reverse proxy such as Render):** Parses comma-separated `X-Forwarded-For` tokens right-to-left and picks the **right-most valid IP address** (`reversed(xff.split(","))`). Because a trusted TLS proxy appends the true TCP peer IP at the right end of `X-Forwarded-For`, an attacker spoofing arbitrary left-most IPs (`X-Forwarded-For: 1.2.3.4`) cannot forge a fresh bucket key. (Note: multi-hop CDN + proxy chains require stripping known internal proxy hops if adopted later.)

---

## 4. Policy-Derived Role Matrix (`policy/lending_policy.md` v1.1)

Roles allowed: `officer`, `senior_officer`, `admin`. Enforcement lives centrally in `api/deps.py` (`require_underwriter`, `require_admin`) and `api/security.py` (`authorize_decision_submission`), derived strictly from `policy/lending_policy.md` Sections 8 (`R-8.1`–`R-8.4`) and 10 (`R-10.1`–`R-10.4`):

| Capability / Endpoint | `officer` | `senior_officer` | `admin` | Governing Rules & Documented Conservative Assumptions |
|---|---|---|---|---|
| `GET /health`, `POST /auth/login` | Public | Public | Public | Public minimal health status (`model_loaded`, `artifacts_verified`, model labels; no paths/secrets) and credential exchange. |
| `GET /auth/me`, `POST /auth/logout` | Allow | Allow | Allow | Any active authenticated account. |
| `GET /admin/audit/verify` & CLI officer/audit management | **403** | **403** | Allow | **Conservative assumption:** Segregation of duties separates system administration (`admin`) from credit underwriting decisions (`R-1.4`). |
| Create/list/view application, upload slip, `/score`, `/review`, `/applications/{id}/audit` | Allow | Allow | **403** | Restricted to underwriting roles (`require_underwriter`). |
| First decision on standard cases (`pending_review`, no exception/quarantine) & `R-5.1`/`R-5.2` zone overrides (with reason) | Allow | Allow | **403** | `R-8.2` grants standard officers zone-override and first-decision authority with mandatory written justification. |
| Approve `R-3.1` (employment `< 1` yr) or `R-3.5` (DBR `> 50%`) policy exceptions | **403** | Allow | **403** | `R-10.1` specifies exceptions to tenure (`R-3.1`) and DBR (`R-3.5`) require a senior officer or exception committee (conservatively restricted to `senior_officer`). |
| Escalated recommendation (`escalate_senior_review`) or approving `injection_present` | **403** | Allow | **403** | `R-4.8` & `R-10.2` assign unresolved escalations and prompt-injection quarantines to senior risk review; even `senior_officer` cannot approve `request_documents` / quarantine when blocked by graph deterministic guards (`422 decision_refused`). |
| Second/final decision while `status == awaiting_second_review` (high-value decline `> PKR 1.5M`, material understatement `R-4.6`, or quarantine `R-4.8`) | **403** | Allow (must differ from 1st officer) | **403** | **Conservative assumption (`R-8.3` / `R-10.2`):** While `R-8.3` requires two officers without naming rank on high-value declines, `R-10.2` requires senior review on material discrepancies/injections. Day 20 conservatively requires `senior_officer` for all `awaiting_second_review` sign-offs **and** enforces `second_officer_id != first_officer_id` inside the LangGraph node using verified token identities. (Ambiguities such as `R-4.5` understatement, `R-3.2` vs `R-10.3`, negative `months_old`, and `R-8.3` inclusive/exclusive boundary remain unaltered in agent/policy per Phase 3 audit.) |

---

## 5. Tamper-Evident Audit Log & Limits

- **Hash Chain Formula:** For each row in `{DB_SCHEMA}.audit_log`, `hash = SHA-256(prev_hash + canonical_json({"actor": ..., "action": ..., "entity": ..., "entity_id": ..., "payload": ..., "request_id": ..., "ts": ...}))`, where canonical JSON uses `sort_keys=True, separators=(",", ":")` and UTC microsecond ISO timestamps ending in `Z`. Row `seq=1` links to `GENESIS_HASH` (`"0" * 64`).
- **Concurrency & Trigger Protection:** Writes acquire `pg_advisory_xact_lock` before reading the tail row and inserting; `trg_{SCHEMA}_audit_append_only` blocks all `UPDATE`, `DELETE`, and `TRUNCATE` statements. Client IPs stored on auth/rate-limit events are keyed HMAC-SHA256 digests (`hash_client_ip`) using `JWT_SECRET`, never raw IPs, tokens, or passwords. Each decision stores its graph `audit_record` JSON in Postgres while returning only opaque `audit_id`.
- **Inherent Trust Boundary Limit:** A privileged actor with Postgres schema-owner or superuser credentials can disable or drop `trg_{SCHEMA}_audit_append_only`, modify historical rows, and recompute downstream SHA-256 digests. For cryptographic non-repudiation against a DBA compromise, periodically anchor the latest `(seq, hash)` externally (e.g., an append-only bucket or external transparency log).

---

## 6. Auth & Rate-Limit Settings Summary

| Setting | Default | Purpose |
|---|---|---|
| `JWT_SECRET` | *(required `>= 32` chars)* | HS256 signing key; startup fails if shorter/empty (unless offline `TEST_JWT_SECRET` test override). |
| `JWT_TTL_MINUTES` | `30` | Bearer token lifetime (`>= 1` min); `JWT_LEEWAY_SECONDS = 5`. |
| `TRUST_PROXY` | `false` | Enables right-most `X-Forwarded-For` IP extraction behind trusted proxy. |
| `DOCS_ENABLED` | `true` (`false` recommended in prod) | Serves `/docs`, `/redoc`, `/openapi.json` only when `true`. |
| `RATE_LIMIT_LOGIN_PER_MIN` | `5` | Per-IP sliding-window cap on `POST /auth/login`. |
| `RATE_LIMIT_UNAUTH_PER_MIN` | `30` | Per-IP sliding-window cap across unauthenticated login attempts. |
| `RATE_LIMIT_AUTH_PER_MIN` | `120` | Per-officer sliding-window cap across authenticated API requests. |
| `RATE_LIMIT_SCORE_PER_MIN` | `6` | Per-officer sliding-window cap on `POST /applications/{id}/score`. |
| `RATE_LIMIT_UPLOAD_PER_MIN` | `10` | Per-officer sliding-window cap on `POST /applications/{id}/documents`. |
| Account Lockout | `5` failures -> `15` min | DB-persisted failed counter + `locked_until`; resets to `0` on login success. |

---

## 7. Known Day 20 Security Limitations

1. **Symmetric JWT (`HS256`):** One shared `JWT_SECRET` signs and verifies tokens (no key rotation metadata/`kid` or asymmetric `RS256`/`EdDSA` yet).
2. **No Refresh Tokens / MFA / Self-Service Password Reset:** Officers re-authenticate via `/auth/login` when the 30-minute JWT expires; accounts and password resets are managed offline by admins via `python -m api.manage`.
3. **Per-Process Rate Limiter & Scoring Semaphore:** `SlidingWindowRateLimiter` and `asyncio.Semaphore` reside in process memory; if `WEB_CONCURRENCY > 1` is enabled under `CHECKPOINT_BACKEND=postgres`, effective limits multiply by worker count (logged as a startup warning). Shared Redis rate limiting is out of scope for Day 20.
4. **Fictional Demo Scope Only:** `DEMO_MODE=true` remains active for this prototype; real borrower PII, live KYC/credit-bureau APIs, and production financial traffic are not permitted.

---

## Day 24 Deployment Hardening (Gateway Key, Client IP Forwarding, Private Artifacts)

1. **BFF-to-API Shared Gateway Key (`API_GATEWAY_KEY`, `REQUIRE_GATEWAY_KEY`):**
   - When `REQUIRE_GATEWAY_KEY=true`, `API_GATEWAY_KEY` must be at least 32 characters or startup fails fast.
   - `RequestIDLoggingMiddleware` verifies `X-Gateway-Key` via `hmac.compare_digest` on every route except `GET /health`. Missing or mismatched keys receive `403 gateway_required` without revealing key proximity and emit a `gateway_rejected` warning log (no secret/header values).
2. **Anti-Spoofing Visitor IP (`X-Client-IP`):**
   - The Next.js BFF (`web/src/lib/bff-security.ts` & `api-server.ts`) strips any browser-supplied `x-gateway-key` or `x-client-ip` headers, extracts the leftmost valid public IP from `x-forwarded-for` (or `x-real-ip`), and attaches `X-Gateway-Key` and `X-Client-IP` on upstream requests.
   - `api/ratelimit.py` trusts `X-Client-IP` **only** when `X-Gateway-Key` has been verified; otherwise it falls back to socket/proxy rules so callers cannot spoof rate-limit buckets.
3. **Private Release Artifact Fetch (`api/artifacts_fetch.py`):**
   - When `ARTIFACTS_SOURCE=github_release`, missing/unverified artifacts are fetched from a private GitHub Release at startup using `ARTIFACTS_GITHUB_TOKEN` (never logged or included in exceptions), verified against the **committed** `artifacts/manifest.json` (never a downloaded manifest), and `Authorization` is stripped on cross-host `302` redirects before downloading from GitHub's asset CDN.
4. **Secret Redaction:** `API_GATEWAY_KEY` and `ARTIFACTS_GITHUB_TOKEN` are registered in `scrub_sensitive_text()` (`api/errors.py`).

---

## P1 Email Authentication & Password Policy

- **Email Login (`api/security.py`, `api/main.py`):** Officer login uses normalized email (Unicode NFKC, trimmed, lowercased, max 254 chars, control-char/whitespace rejected, conservative regex). Lockout counters and per-email rate-limit buckets (`login_email:<norm_email>`) key on normalized email. Unknown email, wrong password, and inactive account all return the same `401` message with dummy-scrypt timing equalization.
- **Audit Log PII Protection (`api/audit.py`):** Raw emails are forbidden in `audit_log` (`FORBIDDEN_AUDIT_KEYS` includes `email`, `raw_email`). Auth events record `officer_id` and `email_hmac` (keyed HMAC-SHA256 via `AUDIT_PII_KEY` or domain-separated `JWT_SECRET`).
- **Configurable Password Policy (`PASSWORD_MIN_LENGTH=8`, `PASSWORD_MAX_LENGTH=12`, `PASSWORD_REQUIRE_UPPERCASE=true`, `PASSWORD_REQUIRE_SPECIAL=true`, `PASSWORD_DENYLIST_ENABLED=true`):** Enforced only at password creation/change/reset (returns machine codes `too_short`, `too_long`, `missing_uppercase`, `missing_special`, `common_password` without echoing passwords); login accepts up to `128` chars so legacy accounts are not locked out.
- **NIST SP 800-63B Note on Max Length 12:** Capping passwords at `12` characters is a weak security choice relative to NIST SP 800-63B, which recommends allowing passphrases of at least `64` characters and avoiding composition rules that encourage predictable substitutions while blocking known-breached passwords. The `8–12` default here is explicitly configurable via `PASSWORD_MIN_LENGTH` and `PASSWORD_MAX_LENGTH` (up to `128`) so deployments can raise the ceiling without code changes.

---

## P2a Deployment Modes & Hardened Upload Validation

- **Explicit Modes (`DEPLOYMENT_MODE=demo|production`):** Replaces boolean `DEMO_MODE` (kept as a non-conflicting legacy alias). `production` fails closed at startup unless `PRODUCTION_ACK_LLM_DATA=I_CONFIRM_PAID_NO_TRAINING_LLM`, `PRODUCTION_ACK_PII=I_CONFIRM_PII_CONTROLS`, `DEMO_LOGIN_HINT=false`, and `SAMPLES_ENABLED=false`.
- **Path Guard in Both Modes:** `api/deps.py` registers `UPLOAD_DIR` via `register_allowed_slip_dir` and sweeps stale temp PDFs in both `demo` and `production`; `mlruns/`, `data/`, and `models/` remain blocked.
- **Upload Validation:** Rejects encrypted PDFs (`document_encrypted`), active content/embedded files (`/JavaScript`, `/JS`, `/Launch`, `/EmbeddedFile`, `/RichMedia`, `/AA`, `/OpenAction` -> `document_active_content`), page-count violations (`document_too_many_pages`), and empty/scanned PDFs (`document_no_text`); supports SHA-256 deduplication, per-application storage quotas (`document_quota_exceeded`), and `DocumentScanner` (`ANTIVIRUS_COMMAND`). See [privacy_notes.md](privacy_notes.md).
- **P2b Production Privacy Controls:** AES-256-GCM encryption at rest (`api/crypto.py`, `DOCUMENT_ENCRYPTION_KEY` + keyring rotation), `DOCUMENT_RETENTION_DAYS` startup/daily byte purge + `senior_officer` deletion endpoints with mandatory audit reason, `VISIBILITY_SCOPE=own_and_assigned` (404 out-of-scope, `POST /applications/{id}/assign`), pre-LLM `redact_sensitive` masking (`src/extract.py`) + disabled production LLM disk cache, and `MIN_INPUT_COVERAGE` gating (`insufficient_inputs`) so low-coverage applications never present numeric risk.
- **P3 Staff Onboarding & Recovery Threat Model:**
  - *No public self-registration:* Accounts are created only by `admin` (`POST /admin/users`) or CLI (`python -m api.manage create-officer --role admin` for the first admin).
  - *Token theft & storage:* 32-byte `secrets.token_urlsafe(32)` tokens are hashed with SHA-256 before DB storage (`user_tokens.token_hash`), compared in constant time (`hmac.compare_digest`), single-use (`used_at`), purpose-scoped (`invite` vs `reset`), and masked in `production` console logs (`?token=[REDACTED]`) and error scrubbers. The web UI strips `?token=...` immediately via `history.replaceState`.
  - *Account enumeration:* `POST /auth/forgot-password` always returns HTTP `200` with the same message and runs `dummy_password_verify` timing padding for unknown/inactive/invited emails.
  - *Host-header reset poisoning:* Invite and reset links are constructed exclusively from configured `WEB_BASE_URL` (`api/email.py`), never from request `Host` or `Origin` headers.
  - *Brute force & session revocation:* `/auth/forgot-password` is rate-limited per IP and per normalized email (`RATE_LIMIT_FORGOT_PASSWORD_PER_MIN`); `/auth/accept-invite` and `/auth/reset-password` are rate-limited per IP and enforce `PasswordPolicyConfig`; completing `/auth/reset-password` updates `password_changed_at` so prior JWTs (`iat < password_changed_at`) are rejected.
  - *Last-admin protection:* `POST /admin/users/{id}/deactivate` and `PATCH /admin/users/{id}/role` refuse self-deactivation and refuse disabling or demoting the last active `admin`.
