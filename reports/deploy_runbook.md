# LendSense Deployment Runbook (Render + Vercel + Neon + Private GitHub Release)

Architecture: **Browser -> Vercel Next.js BFF (`sin1`) -> Render Docker FastAPI (`singapore`, 1 worker) -> Neon Postgres (`ap-southeast-1`, PgBouncer pooled)**.

---

## 0. Prerequisites & Hard Rules

- **NEVER** paste `GEMINI_API_KEY`, `DATABASE_URL`, `JWT_SECRET`, `API_GATEWAY_KEY`, `ARTIFACTS_GITHUB_TOKEN`, or officer passwords into chat, git commits, or screenshots.
- Keep `DEMO_MODE=true` and `DOCS_ENABLED=false` in production.

---

## 1. Apply `.gitignore` & Commit Code

1. Confirm `git status` shows only intended files (`artifacts/manifest.json`, `artifacts/README.md`, code, workflows, docs) and **NO** weight files (`artifacts/xgb_final.json`, etc. must remain ignored by `artifacts/*` in `.gitignore`) and **NO** `.env`.
2. Commit and push your repository to GitHub; verify GitHub Actions CI (`ci.yml`) is green.

---

## 2. Generate Drift Reference Locally

```powershell
.\.venv\Scripts\python.exe -m src.make_drift_reference
```

Confirm `artifacts/drift_reference.json` (`9,761` B) and `models/drift_reference.json` were created and `artifacts/manifest.json` now includes the `"drift_reference"` entry with matching `size_bytes` and `sha256`.

---

## 3. Create Private Artifacts Repository & Release `v1`

1. Create a **private** GitHub repository (e.g., `<your-user>/lendsense-artifacts`).
2. Locally verify the SHA-256 of all six files in `artifacts/` against `artifacts/manifest.json` before uploading:
   ```powershell
   .\.venv\Scripts\python.exe -c "import hashlib, json; from pathlib import Path; m=json.loads(Path('artifacts/manifest.json').read_text()); [print(k, hashlib.sha256(Path(v['relative_path']).read_bytes()).hexdigest()==v['sha256']) for k,v in m['artifacts'].items()]"
   ```
   Expected: `True` for all 6 entries (`xgb_final`, `final_model_meta`, `calibrator_isotonic`, `policy_thresholds`, `categories`, `drift_reference`).
3. Create Release tag `v1` in the private repo and attach those **exact 6 files** from `artifacts/`.

---

## 4. Create Fine-Grained Read-Only GitHub Token

1. GitHub Settings -> Developer settings -> Personal access tokens -> **Fine-grained tokens** -> Generate new token.
2. Scope: **Only select repositories** -> `<your-user>/lendsense-artifacts`.
3. Permissions: **Repository permissions -> Contents -> Read-only**.
4. Expiration: **90 days** (record the expiry date in your password manager).
5. Copy the token (`ARTIFACTS_GITHUB_TOKEN`) directly into your password manager / Render env only.

---

## 5. Generate Production Secrets Locally

Run twice (once for `JWT_SECRET`, once for `API_GATEWAY_KEY`) and store both in your password manager:

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```

---

## 6. Neon Postgres (`ap-southeast-1` Singapore)

1. Confirm `DATABASE_URL` in your local `.env` uses Neon's **pooled** endpoint (`-pooler...aws.neon.tech`) with `sslmode=require`.
2. Apply migration `002` once on the real `app` schema and verify the audit chain:
   ```powershell
   .\.venv\Scripts\python.exe -m api.manage migrate
   .\.venv\Scripts\python.exe -m api.manage verify-audit
   ```
   Expected: `002_monitoring.sql` applied, `Audit chain verified OK`.
3. Create real officer / senior_officer / admin accounts interactively if not already created:
   ```powershell
   .\.venv\Scripts\python.exe -m api.manage create-officer --username <name> --role officer|senior_officer|admin
   ```

---

## 7. Render Web Service (Singapore, Free, Docker)

1. Create a new **Web Service** from your GitHub repo (or import `render.yaml` Blueprint).
   - Runtime: **Docker**, Region: **Singapore**, Plan: **Free**, Dockerfile Path: `./Dockerfile`, Health Check Path: `/health`, Instances: `1`.
   - Under Settings -> Build & Deploy, set **Auto-Deploy** to **After CI Checks Pass** (or Manual).
2. Set the secret & deployment env vars (`sync: false` in `render.yaml`):
   - `DATABASE_URL` (Neon pooled URL)
   - `GEMINI_API_KEY`
   - `JWT_SECRET` (from Step 5)
   - `API_GATEWAY_KEY` (from Step 5)
   - `ARTIFACTS_GITHUB_TOKEN` (from Step 4)
   - `ARTIFACTS_GITHUB_REPO` (`<your-user>/lendsense-artifacts`)
   - `CORS_ORIGINS` (your Vercel URL, e.g. `https://<your-app>.vercel.app`)
   - Confirm non-secret defaults match `render.yaml` (`MODEL_DIR=/tmp/artifacts`, `ARTIFACTS_SOURCE=github_release`, `ARTIFACTS_RELEASE_TAG=v1`, `REQUIRE_GATEWAY_KEY=true`, `TRUST_PROXY=true`, `WEB_CONCURRENCY=1`, `DAILY_SCORE_LIMIT=100`).
3. Deploy and watch logs for `artifacts_ready downloaded=6 skipped_valid=0 missing_optional=0` (no secrets logged).
4. Verify `GET https://<render-url>/health` returns HTTP `200` with `"status": "ok"`, `"model_loaded": true`, `"artifacts_verified": true`.

---

## 8. Vercel Web App

1. Import the same GitHub repo on Vercel with **Root Directory: `web`**, Framework: **Next.js**.
2. Set **Server-Only** Environment Variables (Production):
   - `API_BASE_URL` = `https://<render-url>` (no trailing slash)
   - `API_GATEWAY_KEY` = exact same value as Render `API_GATEWAY_KEY` (from Step 5)
3. Deploy and confirm `web/vercel.json` targets `sin1` (Singapore). Verify the live `/login` page loads over HTTPS and sets `HttpOnly; Secure; SameSite=Strict` cookies on login.

---

## 9. Post-Deploy Verification

From your laptop (never commit or paste env values):

```powershell
$env:WEB_URL="https://<your-app>.vercel.app"
$env:API_URL="https://<your-api>.onrender.com"
$env:CHECK_EMAIL="<test-officer-email>"
$env:CHECK_PASSWORD="<test-officer-password>"
.\.venv\Scripts\python.exe scripts\post_deploy_check.py --write-report
```

---

## 10. Operations, Rotation & Shutdown

- **Token expiry:** Rotate `ARTIFACTS_GITHUB_TOKEN` before its 90-day expiry in GitHub + Render env.
- **Rotate `JWT_SECRET`:** Update in Render env and redeploy — **all existing officer JWT sessions are immediately invalidated**.
- **Rotate `API_GATEWAY_KEY`:** Update simultaneously in Render env and Vercel env and redeploy both.
- **Purge demo data:** `.\.venv\Scripts\python.exe -m api.manage purge-demo-data --yes-i-am-sure` (preserves `officers`, `audit_log`, `daily_usage`, `schema_migrations`, `public.policy_rules`).
- **Take demo offline quickly:** Suspend the Render web service or set `DAILY_SCORE_LIMIT=0` / rotate `API_GATEWAY_KEY`.
- **Keepwarm trade-off:** `.github/workflows/keepwarm.yml` is manual-only (`workflow_dispatch`). Enabling a 14-minute cron would consume ~720+ Render free-tier hours/month (Render free tier grants 750 hours/month across all services).

---

## 11. Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| Cold start takes >90 s | Render free-tier spin-up + 6 artifact downloads + Neon wake | `ServerWaking` retries for 150 s; click **Check now** / **Retry**. |
| `/health` returns `status: "degraded"` | Missing/wrong asset in release `v1` or `ARTIFACTS_GITHUB_TOKEN` expired | Check Render logs for `artifacts_fetch_degraded`; verify release `v1` files & token. |
| `403 gateway_required` from BFF | `API_GATEWAY_KEY` mismatch between Vercel and Render | Re-copy `API_GATEWAY_KEY` to both and redeploy. |
| `429` login lockout for all users | `REQUIRE_GATEWAY_KEY` false or `X-Client-IP` not trusted | Confirm `REQUIRE_GATEWAY_KEY=true` on Render and Vercel BFF sends `X-Client-IP`. |

---

## 12. P1 Email Auth Stepwise Rollout

1. **Apply additive migration `003_email_auth.sql`** to `app` schema (`python -m api.manage migrate`).
2. **Assign emails to existing accounts** before deploying the new API (`python -m api.manage set-officer-email --officer-id <ID> --email <EMAIL>` for `officer1`, `officer2`, `senior1`, `senior2`, `admin1`; verify with `python -m api.manage list-officers`).
3. **Deploy Render API and Vercel Web together** (ensuring `PASSWORD_MIN_LENGTH=8`, `PASSWORD_MAX_LENGTH=12`, `PASSWORD_REQUIRE_UPPERCASE=true`, `PASSWORD_REQUIRE_SPECIAL=true`, `PASSWORD_DENYLIST_ENABLED=true` are set in Render).

---

## 13. Running a Separate Production Environment (P2a)

1. Provision a **separate** Neon Postgres database/schema, Render service, and **paid billing-enabled** Gemini API key (with non-training terms verified; see [privacy_notes.md](privacy_notes.md)).
2. Apply migrations including `004_document_limits.sql` (`python -m api.manage migrate`).
3. Set `DEPLOYMENT_MODE=production`, `SAMPLES_ENABLED=false`, `DEMO_LOGIN_HINT=false`, `PRODUCTION_ACK_LLM_DATA=I_CONFIRM_PAID_NO_TRAINING_LLM`, and `PRODUCTION_ACK_PII=I_CONFIRM_PII_CONTROLS` (do not set `DEMO_MODE=true`).
4. Optionally configure `ANTIVIRUS_COMMAND`, `MAX_UPLOAD_BYTES` (default `5242880`), `MAX_PDF_PAGES` (default `10`), and `MAX_DOCUMENTS_PER_APP` (default `20`).
| Neon connection error / timeout | Neon free-tier compute auto-suspended | Retry after 3–5 s; verify pooled (`-pooler`) `DATABASE_URL`. |
| Gemini `429` / template fallback | Free-tier Gemini quota hit | Template memo fallback still completes scoring cleanly. |
| CSP script error in browser | Missing nonce on custom script | Verify `web/src/proxy.ts` is active and no inline `<script>` lacks `nonce`. |

---

## 12. UNVERIFIED ASSUMPTIONS (Render / Vercel)

1. **Render Blueprint (`render.yaml`) `autoDeploy: false` + "After CI Checks Pass":** Verified `type: web`, `runtime: docker`, `region: singapore`, `plan: free`, `sync: false` from Render docs; the exact UI toggle name for gating Render auto-deploy on GitHub Actions CI is assumed to be configured in the Render dashboard.
2. **Render Singapore free-tier cold-start & artifact download latency:** Exact end-to-end wake + GitHub Release download duration on Render free CPU (`0.1` vCPU) cannot be measured offline and is unverified until Step 9 runs.
3. **Vercel `sin1` region on Hobby plan:** Vercel Hobby docs confirm single-region selection and `regions: ["sin1"]` in `vercel.json`; whether your specific Vercel account/plan honours `sin1` without project-settings override should be verified in Vercel Project Settings -> Functions after import.
4. **Vercel Fluid Compute `maxDuration: 60`:** Verified Hobby Fluid compute supports up to `300 s`, and `src/app/api/bff/[...path]/route.ts` exports `maxDuration = 60`; actual upstream timeout behaviour under Render cold-start is unverified until Step 9.

---

## P2b Production Encryption & Environment Setup

1. **Generate a 32-byte AES-256-GCM key** (never print or commit it):
   ```powershell
   python -c "import os, base64; print(base64.b64encode(os.urandom(32)).decode())"
   ```
   Set `DOCUMENT_ENCRYPTION_KEY=<generated>` and `DOCUMENT_ENCRYPTION_KEY_ID=k1` in the production Render environment.
2. **Rotate keys without downtime:**
   - Generate a new key (`k2`), set `DOCUMENT_ENCRYPTION_KEY=<new_k2>`, `DOCUMENT_ENCRYPTION_KEY_ID=k2`, and keep `k1` in `DOCUMENT_ENCRYPTION_KEYRING=k1:<old_k1>,k2:<new_k2>` until all `k1` documents expire or are purged.
3. **Production startup flags (separate production service):**
   - `DEPLOYMENT_MODE=production`
   - `PRODUCTION_ACK_LLM_DATA=I_CONFIRM_PAID_NO_TRAINING_LLM`
   - `PRODUCTION_ACK_PII=I_CONFIRM_PII_CONTROLS`
   - `VISIBILITY_SCOPE=own_and_assigned`, `DOCUMENT_RETENTION_DAYS=90`, `MIN_INPUT_COVERAGE=0.5`, `REDACT_PII_BEFORE_LLM=true`
4. **Apply migration 005** on the target schema before deploying:
   ```powershell
   python -m api.manage migrate
   ```

---

## P3 Staff Onboarding, First Admin & SMTP Setup

1. **Apply migration 006** on the target schema before deploying:
   ```powershell
   python -m api.manage migrate
   ```
2. **Bootstrap the first administrator via CLI only** (there is no public self-registration):
   ```powershell
   python -m api.manage create-officer --email admin@example.test --full-name "Primary Admin" --role admin
   ```
3. **Configure `WEB_BASE_URL` and `EmailSender`:**
   - Set `WEB_BASE_URL=https://<your-vercel-domain>` so invite (`/accept-invite`) and reset (`/reset-password`) links are never derived from request `Host` headers.
   - For development/testing, keep `EMAIL_SENDER=console`. For production email delivery via a free SMTP relay (e.g., Brevo / Resend / Mailgun / Postmark SMTP):
     - Set `EMAIL_SENDER=smtp`, `SMTP_HOST`, `SMTP_PORT=587`, `SMTP_USERNAME`, `SMTP_PASSWORD` (secret, never logged/committed), `SMTP_FROM`.
     - **Recommended DNS records** on your sending domain: publish an **SPF** `TXT` record authorizing the relay and enable **DKIM** signing + **DMARC** (`p=quarantine` or `p=reject`) in your relay dashboard to prevent invite/reset emails from landing in spam.


---

## P7 Ordered Stepwise Live Rollout (Demo -> Production-Upgrade)

Execute these steps **in order** against the live deployment (never commit secrets or run migrations against `app` from untrusted shells):

1. **Neon Backup / Branch:**
   - In the Neon Console, create a pre-upgrade **Branch** (or snapshot) of the `main` database before applying migrations.
2. **Apply Additive Migrations (`003`–`006`) to the `app` Schema:**
   ```powershell
   # Ensure DATABASE_URL points to the live Neon Postgres instance
   python -m api.manage migrate
   ```
   This applies `003_email_auth.sql`, `004_document_limits.sql`, `005_privacy_controls.sql`, and `006_staff_onboarding.sql` idempotently.
3. **Assign Emails to Existing Officers (before deploying new API/Web):**
   ```powershell
   python -m api.manage set-officer-email --officer-id OFF-01 --email officer1@example.test
   python -m api.manage set-officer-email --officer-id OFF-02 --email officer2@example.test
   python -m api.manage set-officer-email --officer-id SEN-01 --email senior1@example.test
   python -m api.manage set-officer-email --officer-id SEN-02 --email senior2@example.test
   python -m api.manage set-officer-email --officer-id ADM-01 --email admin1@example.test
   ```
   *(Verify exact IDs first with `python -m api.manage list-officers`.)*
4. **Configure Render & Vercel Environment Variables (names only; mark secrets as Secret):**
   - **API (Render):** `DEPLOYMENT_MODE=demo` (or `production` only with checklist below), `WEB_BASE_URL=https://<vercel-domain>`, `EMAIL_SENDER=console|smtp`, `SMTP_HOST`, `SMTP_PORT=587`, `SMTP_USERNAME`, `SMTP_PASSWORD` (**secret**), `SMTP_FROM`, `AUDIT_PII_KEY` (**secret**, optional; defaults to HMAC derived from `JWT_SECRET`), `DOCUMENT_ENCRYPTION_KEY` (**secret**, required in `production`), `DOCUMENT_ENCRYPTION_KEY_ID`, `DOCUMENT_ENCRYPTION_KEYRING` (**secret**, on rotation), `VISIBILITY_SCOPE`, `DOCUMENT_RETENTION_DAYS`, `MIN_INPUT_COVERAGE`, `REDACT_PII_BEFORE_LLM`.
   - **Web (Vercel):** `API_BASE_URL`, `API_GATEWAY_KEY` (**secret**), `APP_ORIGIN` / `NEXT_PUBLIC` avoided (server-only env vars).
5. **Deploy Order:**
   - Deploy **Render API** first and wait for `GET /health` -> `200 OK`.
   - Deploy **Vercel Web** second so BFF routes and `/login` (email) match the upgraded API.
6. **Post-Deploy Verification (`scripts/post_deploy_check.py`):**
   ```powershell
   $env:WEB_URL = "https://<vercel-domain>"
   $env:API_URL = "https://<render-api-domain>"
   $env:CHECK_EMAIL = "officer1@example.test"
   $env:CHECK_PASSWORD = "<prompted-password>"
   $env:CHECK_MODE = "demo" # or "production"
   python scripts/post_deploy_check.py
   ```
   Confirm `API direct /applications (no gateway key)` returns **strict `403`** with code `gateway_required`, `GET /api/bff/config` returns `200`, and `/api/auth/login` + logout replay pass.
7. **Rollback Plan:**
   - Migrations `003`–`006` are additive (`username` remains nullable; legacy rows without encryption key stay readable).
   - If an issue occurs after deploy: roll back Vercel Web and Render API to the previous release image/commit. If rolling back before `003` email-only login, restore from the Step 1 Neon snapshot/branch only if schema rollback is strictly required.

---

## Production Environment Checklist

- [ ] **Paid LLM Configuration:** `GEMINI_API_KEY` belongs to a paid billing-enabled tier whose terms do not use prompts/responses for model training; `PRODUCTION_ACK_LLM_DATA=I_CONFIRM_PAID_NO_TRAINING_LLM`.
- [ ] **PII Controls Acknowledgement:** `PRODUCTION_ACK_PII=I_CONFIRM_PII_CONTROLS` and `REDACT_PII_BEFORE_LLM=true`.
- [ ] **Encryption at Rest:** `DOCUMENT_ENCRYPTION_KEY` (32-byte base64, **secret**) and `DOCUMENT_ENCRYPTION_KEY_ID` set; rotation keyring procedure tested.
- [ ] **Retention & Purge:** `DOCUMENT_RETENTION_DAYS=90` (explicitly set; sweeper + `purge-expired` CLI verified).
- [ ] **SMTP & `WEB_BASE_URL`:** `EMAIL_SENDER=smtp`, `SMTP_*` credentials set, SPF/DKIM/DMARC configured, and `WEB_BASE_URL` pinned to the canonical HTTPS origin.
- [ ] **Visibility Scope:** `VISIBILITY_SCOPE=own_and_assigned`; `SAMPLES_ENABLED=false`; `DEMO_LOGIN_HINT=false`.
- [ ] **Backups & Monitoring:** Neon automated backups/PITR enabled, `/admin` `Monitoring` + `Audit` chain verification checked, and an internal incident response contact documented.

### Required Before Any Real Customer Data Is Used
1. **Legal & Compliance Review:** Privacy notice, borrower consent, data residency (Neon/Render Singapore, Vercel), and SBP/regulatory underwriting governance sign-off.
2. **Model Validation on Local Data:** Re-validate and recalibrate the credit model on real Pakistani borrower outcomes (current frozen model was trained on Home Credit proxy features, ~13/205 inputs supplied in demo).
3. **OCR Strategy:** Add an explicit OCR/review pipeline if scanned/image-only salary slips must be supported (`document_no_text` currently rejects scans).
