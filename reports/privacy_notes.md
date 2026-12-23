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
