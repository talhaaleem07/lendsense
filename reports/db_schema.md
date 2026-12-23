# LendSense Day 20 Postgres Database Schema & Persistence Architecture

## 1. Overview & Schema Isolation

Day 20 moves all persistent API and LangGraph workflow state from local SQLite files and disk uploads into **Neon PostgreSQL**, designed for ephemeral container hosting (such as Render free tier) where local disk is wiped on every restart or redeploy.

- **Target Application Schema (`DB_SCHEMA`, default `app`):** Controlled by environment variable `DB_SCHEMA` (validated against `^[A-Za-z_][A-Za-z0-9_]{0,62}$`; `public` and `pg_*` are strictly forbidden by `validate_schema_name` in `api/db.py`).
- **Frozen Reference Data (`public.policy_rules`):** The frozen `public.policy_rules` table (`56` pgvector rows, `35a2d0b45c0fe561ae5f443399833d08394ae6d062d1947b1db9fad16e37e21e` content hash) stays untouched in `public` and is read exclusively via `PooledPolicyStore` (`psycopg_pool.ConnectionPool(min_size=1, max_size=4)`).

---

## 2. Entity-Relationship Diagram

```mermaid
erDiagram
    officers ||--o{ revoked_tokens : revokes
    officers ||--o{ applications : creates
    officers ||--o{ documents : uploads
    officers ||--o{ decisions : first_reviewer
    officers ||--o{ decisions : second_reviewer
    applications ||--o{ documents : has_versions
    applications ||--o{ score_results : has_scores
    documents ||--o{ score_results : scored_against
    applications ||--o{ decisions : has_decisions
    score_results ||--o{ decisions : decided_from

    officers {
        text id PK
        text username
        text password_hash
        text role
        boolean active
        int failed_login_count
        timestamptz locked_until
        timestamptz created_at
        timestamptz last_login_at
    }

    revoked_tokens {
        text jti PK
        text officer_id FK
        timestamptz expires_at
        timestamptz revoked_at
    }

    applications {
        bigserial seq
        text id PK
        text client_reference
        text full_name
        text employer_name
        text designation
        double precision employment_years
        bigint declared_monthly_income
        bigint requested_loan_amount
        int loan_term_months
        jsonb model_inputs
        text status
        text active_thread_id
        text created_by FK
        timestamptz created_at
        timestamptz updated_at
    }

    documents {
        text id PK
        text application_id FK
        int version
        text filename_sanitized
        int size_bytes
        text sha256
        int page_count
        boolean demo_marker_verified
        bytea content
        text uploaded_by FK
        timestamptz uploaded_at
    }

    score_results {
        text id PK
        text application_id FK
        text document_id FK
        boolean is_current
        double precision raw_probability
        double precision calibrated_probability
        text zone
        jsonb flags
        bigint verified_net_salary
        text recommendation
        boolean requires_second_review
        jsonb factors
        jsonb supporting_rules
        text memo
        text memo_source
        jsonb errors
        text model_sha256
        text model_version
        text calibrator_version
        text policy_version
        jsonb thresholds
        text graph_thread_id
        jsonb payload
        timestamptz created_at
    }

    decisions {
        bigserial seq
        text id PK
        text application_id FK
        text score_result_id FK
        text graph_thread_id
        text action
        text reason
        text officer_id FK
        text second_officer_id FK
        boolean requires_second_review
        text pending_stage
        text final_action
        jsonb first_review
        jsonb second_review
        text status_after
        text audit_id
        timestamptz created_at
    }

    audit_log {
        bigserial seq PK
        timestamptz ts
        text actor
        text action
        text entity
        text entity_id
        text request_id
        jsonb payload
        text prev_hash
        text hash
    }

    schema_migrations {
        text version PK
        text checksum
        timestamptz applied_at
    }
```

In addition, `SchemaPostgresSaver.setup()` creates and manages the four LangGraph checkpointer tables inside `{DB_SCHEMA}`:

- `{DB_SCHEMA}.checkpoint_migrations` (`v INTEGER PRIMARY KEY`)
- `{DB_SCHEMA}.checkpoints` (`thread_id`, `checkpoint_ns`, `checkpoint_id`, `parent_checkpoint_id`, `type`, `checkpoint JSONB`, `metadata JSONB`)
- `{DB_SCHEMA}.checkpoint_blobs` (`thread_id`, `checkpoint_ns`, `channel`, `version`, `type`, `blob BYTEA`)
- `{DB_SCHEMA}.checkpoint_writes` (`thread_id`, `checkpoint_ns`, `checkpoint_id`, `task_id`, `idx`, `channel`, `type`, `blob BYTEA`, `task_path TEXT`)

---

## 3. Tables, Constraints & Indexes

| Table | Purpose | Key Constraints (`NOT NULL` / `CHECK` / `UNIQUE` / `FK`) | Indexes |
|---|---|---|---|
| `officers` | Authenticated officer/admin credentials & DB lockout state | `role IN ('officer', 'senior_officer', 'admin')`; `failed_login_count >= 0`; case-insensitive unique username | `PK (id)`; unique index `idx_{SCHEMA}_officers_username_lower ON (lower(username))` |
| `revoked_tokens` | Persist logged-out JWT `jti` entries across restarts | `officer_id REFERENCES officers(id)` | `PK (jti)`; `idx_{SCHEMA}_revoked_tokens_expires ON (expires_at)` |
| `applications` | Underwriting intake payload, validated `model_inputs`, status machine | `employment_years 0..60`; `declared_monthly_income 1..10^9`; `requested_loan_amount 1..10^9`; `loan_term_months 1..600`; `status IN ('received','document_uploaded','scoring','pending_review','awaiting_second_review','decided','documents_requested','escalated')`; `created_by FK` | `PK (id)`; `idx_{SCHEMA}_applications_status_created ON (status, created_at DESC, seq DESC)` |
| `documents` | Versioned synthetic PDF bytes (`bytea`) & sanitized metadata | `version >= 1`; `size_bytes 1..2097152`; `char_length(sha256) = 64`; `page_count 1..3`; `octet_length(content) 1..2097152`; `UNIQUE (application_id, version)`; `application_id FK`, `uploaded_by FK` | `PK (id)`; `idx_{SCHEMA}_documents_app_version ON (application_id, version DESC)` |
| `score_results` | Persisted scoring outputs, unrounded calibrated probabilities, memo & policy rules | `raw_probability` and `calibrated_probability` nullable or bounded `0.0..1.0`; `application_id FK`, `document_id FK` | `PK (id)`; `idx_{SCHEMA}_score_results_app_created ON (application_id, created_at DESC)` |
| `decisions` | First/second-review officer decisions and audit link (`audit_id`) | `action IN ('approve','decline','request_documents','escalate')`; `final_action` in same enum or `NULL`; `status_after IN ('awaiting_second_review','decided','documents_requested','escalated')`; FKs to `applications`, `score_results`, `officers` | `PK (id)`; `idx_{SCHEMA}_decisions_app ON (application_id, seq DESC)` |
| `audit_log` | Append-only SHA-256 hash-chained security & underwriting ledger | Trigger `trg_{SCHEMA}_audit_append_only` (`BEFORE UPDATE OR DELETE OR TRUNCATE`) raises exception; writes serialized via `pg_advisory_xact_lock` | `PK (seq)`; `idx_{SCHEMA}_audit_log_entity ON (entity, entity_id, seq)` |
| `schema_migrations` | Applied SQL filenames and SHA-256 checksums | Primary key `version` | `PK (version)` |

---

## 4. Migrations, Concurrency & PgBouncer Compatibility

### Migration List
1. **`api/migrations/001_init.sql`**: Creates `officers`, `revoked_tokens`, `applications`, `documents`, `score_results`, `decisions`, `audit_log`, indexes, and `prevent_audit_log_mutation()` trigger inside `{SCHEMA}`.
2. **`SchemaPostgresSaver.setup()`** (`langgraph-checkpoint-postgres` 10 built-in migrations `v=0..9`): Executed automatically by `python -m api.manage migrate` unless disabled, creating the four LangGraph checkpoint tables and `CONCURRENTLY` thread-ID indexes in `{SCHEMA}`.

The lightweight runner (`api/migrations_runner.py`) creates `{SCHEMA}` and `{SCHEMA}.schema_migrations`, hashes each SQL file (`SHA-256`), executes unapplied files inside a transaction, records their checksums, and **refuses to proceed (`MigrationChecksumError`)** if any already-applied migration file was modified on disk. Re-running `migrate` is idempotent.

### Atomic Multi-Worker Coordination & Transaction Isolation
- **Scoring Claim Lock (`claim_for_scoring`):** Uses `SELECT ... FOR UPDATE` inside a single Postgres transaction on `{SCHEMA}.applications` so concurrent API workers/requests racing on `/score` strictly yield one winner while rivals receive `409 Conflict` / `409 invalid_state`.
- **Linear Audit Chain:** `PostgresRepository.append_audit_event` executes `SELECT pg_advisory_xact_lock(...)` scoped to `{schema}.audit_log` before reading the latest `hash`, ensuring concurrent writers produce a strictly ordered linear SHA-256 chain.
- **PgBouncer Transaction Pooling (`SchemaPostgresSaver`):** Neon's pooled endpoint (`-pooler.`) runs PgBouncer in transaction pooling mode, where session-level `SET search_path` does not persist reliably across backend connections and startup `options=-csearch_path=...` is rejected. Accordingly, `PostgresRepository` schema-qualifies every table directly, and `SchemaPostgresSaver` (`api/db.py`) wraps PostgresSaver's cursor to qualify `checkpoint_migrations`, `checkpoints`, `checkpoint_blobs`, and `checkpoint_writes` with `{DB_SCHEMA}.` on every statement—preventing cross-schema leakage without extra round trips.

---

## 5. Temporary-Schema Testing Strategy

- **Default offline tests (`pytest tests/ -q`):** Run without network using `InMemoryRepository` (and `SqliteRepository` on `tmp_path`) plus a shared repository contract suite (`tests/test_repository_contract.py`) verifying identical state-machine and persistence semantics across backends.
- **Postgres contract & concurrency suite (`RUN_DB_TESTS=1 pytest tests/test_repository_contract.py -v`):** Generates an isolated schema `test_<hex>`, applies `001_init.sql` and `SchemaPostgresSaver.setup()`, verifies migration idempotency and checksum refusal, runs the shared repository contract, stresses multi-thread `claim_for_scoring` and `append_audit_event`, checks DB constraints/triggers/`purge-demo-data`/interrupt-resume across fresh pools, verifies tamper detection, and drops `test_<hex>` (`CASCADE`) in `finally`.
- **Live smoke (`python -m api.smoke`):** Uses an ephemeral `smoke_<hex>` schema with random temporary credentials and drops `smoke_<hex>` in `finally`. `drop_temp_schema()` refuses any schema not prefixed with `test_` or `smoke_`.

---

## 6. Ephemeral-Disk Rationale

Free-tier PaaS hosts wipe container filesystems on restarts, deploys, and horizontal scaling events:
1. **Uploaded PDFs live in Postgres `bytea` (`documents.content`):** Never retained permanently on local disk. During `/score`, `temp_slip_file()` (`api/storage.py`) writes the PDF bytes to a `UUID4.pdf` path inside registered `UPLOAD_DIR` (`api_uploads/`), runs extraction, and **always unlinks the temporary file in a `finally` block**. Any stale `.pdf` files left behind by an abrupt `SIGKILL` are swept at startup (`sweep_stale_temp_pdfs`).
2. **Graph Checkpoints live in Postgres (`SchemaPostgresSaver`):** `GET /review` and `POST /decision` resume from `{DB_SCHEMA}.checkpoints` cleanly after process termination (`thread_id == application_id`).
3. **Auth state & tamper-evident logs live in Postgres:** Account lockouts (`locked_until`), token revocations (`revoked_tokens`), and security/decision audit history (`audit_log`, including each agent run's `audit_record`) survive restarts and container replacement.

---

## 7. Day 24 Migration (`002_monitoring.sql`)

`api/migrations/002_monitoring.sql` adds two tables in `{DB_SCHEMA}`:

| Table | Purpose | Key Constraints | Indexes |
|---|---|---|---|
| `daily_usage` | Atomic UTC daily scoring cap counter (`DAILY_SCORE_LIMIT`) | `day DATE PRIMARY KEY`, `score_runs INTEGER NOT NULL CHECK (score_runs >= 0)`, `updated_at TIMESTAMPTZ NOT NULL` | PK `(day)` |
| `drift_observations` | Per-scoring feature & calibrated probability snapshots for PSI drift (`GET /admin/drift`) | `id TEXT PRIMARY KEY`, `application_id TEXT NOT NULL REFERENCES {SCHEMA}.applications(id) ON DELETE CASCADE`, `calibrated_probability DOUBLE PRECISION NOT NULL CHECK (calibrated_probability >= 0.0 AND calibrated_probability <= 1.0)`, `zone TEXT NOT NULL CHECK (zone IN ('low', 'medium', 'high'))`, `features JSONB NOT NULL` | `idx_{SCHEMA}_drift_obs_created ON (created_at DESC)` |

- `purge_demo_records()` deletes `drift_observations` (cascading or directly) when clearing demo applications, while **preserving `daily_usage`** so resetting demo data cannot bypass the daily LLM quota.

---

## P1 Migration `003_email_auth.sql` (Additive)

- Adds to `{SCHEMA}.officers`: `email TEXT`, `full_name TEXT NOT NULL DEFAULT ''`, `must_change_password BOOLEAN NOT NULL DEFAULT FALSE`, `password_changed_at TIMESTAMPTZ`.
- Drops `NOT NULL` on deprecated `username` (kept nullable for backward-compatible rollout; no login by username).
- Creates partial unique index `idx_{SCHEMA}_officers_email_lower ON {SCHEMA}.officers (lower(email)) WHERE email IS NOT NULL`.

### Migration `005_privacy_controls.sql` (P2b)
- Adds `enc_key_id`, `enc_nonce`, `enc_tag`, and `content_purged_at` to `{SCHEMA}.documents`, and relaxes `octet_length(content) >= 0` so expired document bytes can be purged (`''`) while retaining metadata and SHA-256 hashes.
- Adds `assigned_to` (`TEXT REFERENCES {SCHEMA}.officers(officer_id)`) and `idx_{SCHEMA}_applications_assigned` to `{SCHEMA}.applications` for `VISIBILITY_SCOPE=own_and_assigned`.
- Adds `input_coverage` (`DOUBLE PRECISION`) and `score_status` (`TEXT NOT NULL DEFAULT 'scored'`) to `{SCHEMA}.score_results`.

### Migration `006_staff_onboarding.sql` (P3)
- Adds `status` (`'invited' | 'active' | 'disabled'`, default `'active'`), `invited_at` (`TIMESTAMPTZ`), and `last_login_at` (`TIMESTAMPTZ`) to `{SCHEMA}.officers`.
- Creates `{SCHEMA}.user_tokens` (`id`, `officer_id` FK, `purpose` `'invite'|'reset'`, `token_hash` SHA-256, `expires_at`, `used_at`, `created_at`, `created_by`) with indexes on `(token_hash)` and `(officer_id, purpose, created_at DESC)`.
