# LendSense Production Privacy & LLM Data-Flow Notes (P2a)

## 1. Document & PII Data Flow

1. **Upload & Validation (`api/main.py`):** Uploaded PDFs are read in-memory up to `MAX_UPLOAD_BYTES` (`2 MB` in `demo`, `5 MB` in `production`), checked for `%PDF-` magic bytes, scanned for encryption (`document_encrypted`), active content/embedded files (`document_active_content`), page limits (`MAX_PDF_PAGES`: `3` in `demo`, `10` in `production`), selectable text (`MIN_PDF_TEXT_CHARS=30`, `document_no_text` for scans), optional `DocumentScanner` (`ANTIVIRUS_COMMAND`), SHA-256 deduplication, and per-application storage quotas.
2. **Persistence (`Neon Postgres`):** Validated PDF bytes are stored in `{SCHEMA}.documents.content` (`BYTEA`), and applicant form fields (`full_name`, `employer_name`, `designation`, `declared_monthly_income`) are stored in `{SCHEMA}.applications`.
3. **Ephemeral Scoring Materialization (`api/storage.py`):** During scoring, `temp_slip_file` writes `doc.content` to a UUID-named `.pdf` inside `UPLOAD_DIR` (registered in `ALLOWED_SLIP_DIRS` in both `demo` and `production` modes) and unlinks it in `finally:`.
4. **LLM Egress (`Google Gemini`):**
   - **Extraction (`src/extract.py`):** All `pypdf`-extracted text from the PDF is sent inside `<DOCUMENT_TEXT>...</DOCUMENT_TEXT>` to Gemini.
   - **Memo (`agent/memo.py`):** Sanitized `UNDERWRITING_FACTS` (applicant name, employer, loan amount, term, calibrated risk, rule IDs) is sent to Gemini.
5. **Other Third Parties:**
   - **Render (API host):** Receives HTTP requests and emits structured JSON logs (method, route, status, `request_id`; no request bodies or secrets).
   - **Vercel (Web BFF):** Proxies browser requests to Render with `X-Gateway-Key` and `X-Client-IP`.

---

## 2. Paid vs. Unpaid LLM Data Use & Production Acknowledgements

In `production` mode (`DEPLOYMENT_MODE=production`), startup fails closed unless **both** acknowledgements are set:
- `PRODUCTION_ACK_LLM_DATA=I_CONFIRM_PAID_NO_TRAINING_LLM`: Confirms the operator is using a **paid, billing-enabled** Gemini API project/tier whose current terms do **not** use prompts or outputs to train or improve Google products (as opposed to free-tier APIs where prompts may be logged/reviewed for product improvement). **The operator must re-read the provider's current terms before enabling production.**
- `PRODUCTION_ACK_PII=I_CONFIRM_PII_CONTROLS`: Confirms that the operator accepts responsibility for PII controls required for real borrower data.

**Important:** These two acknowledgements are **startup friction, not technical protection**. They do not redact PII, encrypt database columns, or enforce retention.

---

## 3. What Is NOT Protected Until P2b

Until **P2b** is implemented, `production` mode still has the following gaps:
- **No pre-LLM PII redaction:** Raw CNIC/national IDs, bank accounts/IBANs, addresses, and phone numbers in salary-slip text are still sent to Gemini.
- **No case-level access control:** Any authenticated `officer` or `senior_officer` can list and view all applications in the database.
- **No document retention / TTL purge:** Uploaded PDF versions in `documents.content` are retained indefinitely.
- **No column-level encryption at rest:** Relying solely on Neon disk/provider encryption.
- **No OCR:** Scanned or image-only PDFs are rejected at upload (`document_no_text`).

---

## 4. P2b Privacy & Security Controls (Implemented)

### What Is Now Protected
- **Encryption at Rest (`api/crypto.py`):** Uploaded PDF bytes are encrypted with **AES-256-GCM** using `DOCUMENT_ENCRYPTION_KEY` (32-byte base64) and `DOCUMENT_ENCRYPTION_KEY_ID` (`DOCUMENT_ENCRYPTION_KEYRING` supports zero-downtime key rotation). Production refuses to start without a valid key; decryption occurs in memory only when materializing a short-lived temp file for extraction (deleted in `finally:`). Legacy rows with `enc_key_id IS NULL` remain readable.
- **Retention & Deletion (`api/main.py`, `api/manage.py`):** `DOCUMENT_RETENTION_DAYS` (`0` = keep; production recommended `90`) drives a startup and daily in-process sweeper plus `python -m api.manage purge-expired` to purge expired `documents.content` bytes while preserving metadata, hashes, and the immutable audit chain. `senior_officer` can also delete individual document versions or applications with a mandatory audit `reason` (`DELETE /applications/{id}/documents/{version}`, `DELETE /applications/{id}`).
- **Case-Level Visibility Scope:** `VISIBILITY_SCOPE=own_and_assigned` (production default) restricts `officer` accounts to applications they created or were assigned (`POST /applications/{id}/assign` by `senior_officer`); out-of-scope IDs return `404`. `admin` sees zero applications.
- **Pre-LLM Data Minimization & No Disk LLM Cache:** `redact_sensitive(text)` (`src/extract.py`) masks Pakistani 13-digit CNICs (dashed and plain), emails, IBANs, phone numbers, grouped account numbers, and non-salary long digit runs (`>= 9` digits) before slip text is sent to Gemini. In `production` mode, `DiskLLMCache` is disabled so no slip or memo responses are cached to local disk.
- **Coverage Gate (`MIN_INPUT_COVERAGE`):** Scores with `input_coverage < MIN_INPUT_COVERAGE` (`0.5` in `production`, `0.0` in `demo`) are marked `score_status="insufficient_inputs"` (`recommendation="manual_review"`, `reason="insufficient_model_inputs"`). Numeric risk is withheld from UI/API/memo responses while raw/calibrated audit values are logged for governance.

### What Is Still NOT Protected (Residual Risks)
- **Scanned / Image-Only PDFs:** No OCR is performed; image-only PDFs fail closed with `document_no_text` (`422`) and `request_documents`.
- **Regulatory Compliance:** Technical controls do not substitute for formal legal, SBP (State Bank of Pakistan), or data-protection compliance sign-off, DPIA, or customer consent notices.
- **Third-Party Processing & Data Residency:**
  - **Neon Postgres & Render API:** Hosted in **Singapore** (`ap-southeast-1` / Render `singapore`).
  - **Vercel Web / BFF:** Runs on Vercel's global/regional serverless infrastructure; request metadata and BFF logs transit Vercel.
  - **Google Gemini:** Paid API tier with no-training terms (`PRODUCTION_ACK_LLM_DATA`) still processes redacted slip text and sanitized memo facts on Google's infrastructure.
- **Breach Response Outline:**
  1. **Contain:** Revoke compromised JWTs/API keys, rotate `DOCUMENT_ENCRYPTION_KEY` / `JWT_SECRET` / `API_GATEWAY_KEY`, and set `DEPLOYMENT_MODE` offline or pause Render service if active exfiltration is suspected.
  2. **Assess:** Inspect `audit_log` via `verify-audit`, Render/Vercel request logs (`request_id`), and `documents.content_purged_at` to scope affected applications.
  3. **Notify & Remediate:** Follow applicable legal/regulatory breach notification timelines, re-encrypt or purge affected records (`purge-expired` / `DELETE`), and document post-incident root cause.
