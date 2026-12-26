# LendSense Verified System Facts (Release v1.0.0)

Every fact below is cited to its source file in the repository.

## 1. Deployment Modes & Fail-Closed Guards
- **Modes (`api/config.py`):** `DEPLOYMENT_MODE=demo|production` (default `"demo"`); `DEMO_MODE` kept as legacy alias.
- **Production Fail-Closed (`api/config.py`):** Refuses startup unless `PRODUCTION_ACK_LLM_DATA="I_CONFIRM_PAID_NO_TRAINING_LLM"` and `PRODUCTION_ACK_PII="I_CONFIRM_PII_CONTROLS"` are set, `DOCUMENT_ENCRYPTION_KEY` is valid, and `DEMO_LOGIN_HINT` / `SAMPLES_ENABLED` are `false`.

## 2. Authentication, Roles & Password Policy
- **Auth Mechanism (`api/main.py`, `api/security.py`, `web/src/app/api/auth/`):** Normalized email login (`POST /auth/login`), `GET /auth/me`, `POST /auth/change-password`, `GET /auth/password-policy`; `hashlib.scrypt` password hashes; HS256 JWT (`JWT_TTL_MINUTES=30`) stored exclusively in `HttpOnly; SameSite=Strict` BFF cookies; `5`-attempt lockout (`15` min).
- **Roles (`api/deps.py`, `api/schemas.py`):** `officer`, `senior_officer`, `admin`.
- **Password Policy (`api/config.py`, `web/src/lib/password-policy.ts`):** `PASSWORD_MIN_LENGTH=8`, `PASSWORD_MAX_LENGTH=12`, `PASSWORD_REQUIRE_UPPERCASE=true`, `PASSWORD_REQUIRE_SPECIAL=true`, `PASSWORD_DENYLIST_ENABLED=true`. Enforced on creation/change/invite/reset only (never at login).

## 3. Document Limits, Encryption & Privacy Controls
- **Upload Limits (`api/config.py`):** `MAX_UPLOAD_BYTES` (`2 MiB` demo / `5 MiB` prod), `MAX_PDF_PAGES` (`3` demo / `10` prod), `MIN_PDF_TEXT_CHARS=30`, `MAX_DOCUMENTS_PER_APP=20`, `MAX_APP_STORAGE_BYTES=52428800` (`50 MiB`), optional `ANTIVIRUS_COMMAND`.
- **At-Rest Encryption (`api/crypto.py`, `api/config.py`):** AES-256-GCM via `DOCUMENT_ENCRYPTION_KEY`, `DOCUMENT_ENCRYPTION_KEY_ID="k1"`, `DOCUMENT_ENCRYPTION_KEYRING`.
- **Retention, Visibility & Minimization (`api/config.py`, `src/extract.py`):** `DOCUMENT_RETENTION_DAYS=0` (prod documented `90`), `VISIBILITY_SCOPE="all"|"own_and_assigned"`, `REDACT_PII_BEFORE_LLM=true`, `MIN_INPUT_COVERAGE=0.0` (prod `0.5`).

## 4. Staff Onboarding & Recovery
- **Email & Tokens (`api/email.py`, `api/config.py`, `api/migrations/006_staff_onboarding.sql`):** `EMAIL_SENDER="console"|"smtp"`, `WEB_BASE_URL`, `INVITE_TTL_HOURS=72`, `RESET_TTL_MINUTES=60`, `RATE_LIMIT_FORGOT_PASSWORD_PER_MIN=5`. Single-use 32-byte urlsafe SHA-256 hashed tokens in `user_tokens`.

## 5. Routes, Migrations, Tests & CI
- **FastAPI Endpoints (`api/main.py`):** `33` application routes (`/health`, `/config`, `/auth/{login,logout,me,change-password,password-policy,accept-invite,forgot-password,reset-password}`, `/policy/rules`, `/policy/rules/{rule_id}`, `/applications` CRUD/assign/documents/score/review/decision/audit, `/admin/audit/verify`, `/admin/metrics`, `/admin/drift`, `/admin/users` CRUD/role/actions).
- **Database Migrations (`api/migrations/`):** `6` additive SQL migrations (`001_init.sql`, `002_monitoring.sql`, `003_email_auth.sql`, `004_document_limits.sql`, `005_privacy_controls.sql`, `006_staff_onboarding.sql`).
- **Web Routes (`web/src/app/`):** `11` App Router pages (`/`, `/login`, `/accept-invite`, `/reset-password`, `/account/password`, `/applications`, `/applications/new`, `/applications/[id]`, `/admin`, `/admin/users`, `(app)/page.tsx`) + `5` BFF route handlers (`api/auth/{login,logout,me,change-password}`, `api/bff/[...path]`).
- **Automated Tests:** `242` Python tests collected (`235 passed, 7 skipped` offline with `RUN_DB_TESTS=0` / `RUN_LIVE_TESTS=0`); `16` Vitest files / `61` tests (`npm --prefix web run test`).
- **CI Jobs (`.github/workflows/ci.yml`):** `6` jobs (`python-api`, `python-ml`, `db-tests`, `web`, `docker`, `hygiene`).

## 6. Environment Variable Names (`.env.example`)
- **Secret Names (never logged/committed):** `GEMINI_API_KEY`, `DATABASE_URL`, `JWT_SECRET`, `API_GATEWAY_KEY`, `ARTIFACTS_GITHUB_TOKEN`, `AUDIT_PII_KEY`, `DOCUMENT_ENCRYPTION_KEY`, `DOCUMENT_ENCRYPTION_KEYRING`, `SMTP_USERNAME`, `SMTP_PASSWORD`.
- **Non-Secret Names:** `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`, `DEPLOYMENT_MODE`, `DEMO_MODE`, `SAMPLES_ENABLED`, `DEMO_LOGIN_HINT`, `PRODUCTION_ACK_LLM_DATA`, `PRODUCTION_ACK_PII`, `MAX_UPLOAD_BYTES`, `MAX_PDF_PAGES`, `MIN_PDF_TEXT_CHARS`, `MAX_DOCUMENTS_PER_APP`, `MAX_APP_STORAGE_BYTES`, `ANTIVIRUS_COMMAND`, `UPLOAD_DIR`, `CORS_ORIGINS`, `MAX_CONCURRENT_SCORING`, `MODEL_DIR`, `ARTIFACTS_SOURCE`, `ARTIFACTS_GITHUB_REPO`, `ARTIFACTS_RELEASE_TAG`, `ARTIFACTS_DIR`, `ARTIFACTS_MAX_BYTES`, `REQUIRE_GATEWAY_KEY`, `DAILY_SCORE_LIMIT`, `DRIFT_MIN_SAMPLES`, `DB_SCHEMA`, `REPOSITORY_BACKEND`, `CHECKPOINT_BACKEND`, `JWT_TTL_MINUTES`, `TRUST_PROXY`, `DOCS_ENABLED`, `RATE_LIMIT_LOGIN_PER_MIN`, `RATE_LIMIT_UNAUTH_PER_MIN`, `RATE_LIMIT_AUTH_PER_MIN`, `RATE_LIMIT_SCORE_PER_MIN`, `RATE_LIMIT_UPLOAD_PER_MIN`, `SCORE_STALE_MINUTES`, `PASSWORD_MIN_LENGTH`, `PASSWORD_MAX_LENGTH`, `PASSWORD_REQUIRE_UPPERCASE`, `PASSWORD_REQUIRE_SPECIAL`, `PASSWORD_DENYLIST_ENABLED`, `DOCUMENT_ENCRYPTION_KEY_ID`, `DOCUMENT_RETENTION_DAYS`, `VISIBILITY_SCOPE`, `MIN_INPUT_COVERAGE`, `REDACT_PII_BEFORE_LLM`, `EMAIL_SENDER`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_FROM`, `WEB_BASE_URL`, `INVITE_TTL_HOURS`, `RESET_TTL_MINUTES`, `RATE_LIMIT_FORGOT_PASSWORD_PER_MIN`.

## 7. Live Deployment URLs (`README.md`, `reports/post_deploy_check.md`)
- **Web Portal:** `https://lendsense.vercel.app`
- **API Backend:** `https://lendsense.onrender.com`
