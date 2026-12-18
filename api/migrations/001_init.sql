-- LendSense Day 20 initial Postgres schema inside target {SCHEMA} (never public)

CREATE TABLE IF NOT EXISTS {SCHEMA}.officers (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('officer', 'senior_officer', 'admin')),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    failed_login_count INT NOT NULL DEFAULT 0 CHECK (failed_login_count >= 0),
    locked_until TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_login_at TIMESTAMPTZ
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_{SCHEMA}_officers_username_lower
    ON {SCHEMA}.officers (lower(username));

CREATE TABLE IF NOT EXISTS {SCHEMA}.revoked_tokens (
    jti TEXT PRIMARY KEY,
    officer_id TEXT NOT NULL REFERENCES {SCHEMA}.officers(id),
    expires_at TIMESTAMPTZ NOT NULL,
    revoked_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_revoked_tokens_expires
    ON {SCHEMA}.revoked_tokens (expires_at);

CREATE TABLE IF NOT EXISTS {SCHEMA}.applications (
    seq BIGSERIAL NOT NULL,
    id TEXT PRIMARY KEY,
    client_reference TEXT,
    full_name TEXT NOT NULL,
    employer_name TEXT NOT NULL,
    designation TEXT,
    employment_years DOUBLE PRECISION NOT NULL CHECK (employment_years >= 0 AND employment_years <= 60),
    declared_monthly_income BIGINT NOT NULL CHECK (declared_monthly_income > 0 AND declared_monthly_income <= 1000000000),
    requested_loan_amount BIGINT NOT NULL CHECK (requested_loan_amount > 0 AND requested_loan_amount <= 1000000000),
    loan_term_months INT NOT NULL CHECK (loan_term_months >= 1 AND loan_term_months <= 600),
    model_inputs JSONB NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'received',
            'document_uploaded',
            'scoring',
            'pending_review',
            'awaiting_second_review',
            'decided',
            'documents_requested',
            'escalated'
        )
    ),
    active_thread_id TEXT,
    created_by TEXT NOT NULL REFERENCES {SCHEMA}.officers(id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_applications_status_created
    ON {SCHEMA}.applications (status, created_at DESC, seq DESC);

CREATE TABLE IF NOT EXISTS {SCHEMA}.documents (
    id TEXT PRIMARY KEY,
    application_id TEXT NOT NULL REFERENCES {SCHEMA}.applications(id),
    version INT NOT NULL CHECK (version >= 1),
    filename_sanitized TEXT NOT NULL,
    size_bytes INT NOT NULL CHECK (size_bytes >= 1 AND size_bytes <= 2097152),
    sha256 TEXT NOT NULL CHECK (char_length(sha256) = 64),
    page_count INT NOT NULL CHECK (page_count >= 1 AND page_count <= 3),
    demo_marker_verified BOOLEAN NOT NULL DEFAULT TRUE,
    content BYTEA NOT NULL CHECK (octet_length(content) >= 1 AND octet_length(content) <= 2097152),
    uploaded_by TEXT NOT NULL REFERENCES {SCHEMA}.officers(id),
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (application_id, version)
);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_documents_app_version
    ON {SCHEMA}.documents (application_id, version DESC);

CREATE TABLE IF NOT EXISTS {SCHEMA}.score_results (
    id TEXT PRIMARY KEY,
    application_id TEXT NOT NULL REFERENCES {SCHEMA}.applications(id),
    document_id TEXT NOT NULL REFERENCES {SCHEMA}.documents(id),
    is_current BOOLEAN NOT NULL DEFAULT TRUE,
    raw_probability DOUBLE PRECISION CHECK (
        raw_probability IS NULL OR (raw_probability >= 0.0 AND raw_probability <= 1.0)
    ),
    calibrated_probability DOUBLE PRECISION CHECK (
        calibrated_probability IS NULL OR (calibrated_probability >= 0.0 AND calibrated_probability <= 1.0)
    ),
    zone TEXT NOT NULL,
    flags JSONB NOT NULL,
    verified_net_salary BIGINT,
    recommendation TEXT NOT NULL,
    requires_second_review BOOLEAN NOT NULL,
    factors JSONB NOT NULL,
    supporting_rules JSONB NOT NULL,
    memo TEXT NOT NULL,
    memo_source TEXT NOT NULL,
    errors JSONB NOT NULL,
    model_sha256 TEXT NOT NULL,
    model_version TEXT NOT NULL,
    calibrator_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    thresholds JSONB NOT NULL,
    graph_thread_id TEXT NOT NULL,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_score_results_app_created
    ON {SCHEMA}.score_results (application_id, created_at DESC);

CREATE TABLE IF NOT EXISTS {SCHEMA}.decisions (
    seq BIGSERIAL NOT NULL,
    id TEXT PRIMARY KEY,
    application_id TEXT NOT NULL REFERENCES {SCHEMA}.applications(id),
    score_result_id TEXT NOT NULL REFERENCES {SCHEMA}.score_results(id),
    graph_thread_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('approve', 'decline', 'request_documents', 'escalate')),
    reason TEXT NOT NULL,
    officer_id TEXT NOT NULL REFERENCES {SCHEMA}.officers(id),
    second_officer_id TEXT REFERENCES {SCHEMA}.officers(id),
    requires_second_review BOOLEAN NOT NULL,
    pending_stage TEXT,
    final_action TEXT CHECK (
        final_action IS NULL OR final_action IN ('approve', 'decline', 'request_documents', 'escalate')
    ),
    first_review JSONB,
    second_review JSONB,
    status_after TEXT NOT NULL CHECK (
        status_after IN ('awaiting_second_review', 'decided', 'documents_requested', 'escalated')
    ),
    audit_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_decisions_app
    ON {SCHEMA}.decisions (application_id, seq DESC);

CREATE TABLE IF NOT EXISTS {SCHEMA}.audit_log (
    seq BIGSERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    entity TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    payload JSONB NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_audit_log_entity
    ON {SCHEMA}.audit_log (entity, entity_id, seq);

CREATE OR REPLACE FUNCTION {SCHEMA}.prevent_audit_log_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only; % is prohibited', TG_OP;
END;
$$;

DROP TRIGGER IF EXISTS trg_{SCHEMA}_audit_append_only ON {SCHEMA}.audit_log;
CREATE TRIGGER trg_{SCHEMA}_audit_append_only
    BEFORE UPDATE OR DELETE OR TRUNCATE ON {SCHEMA}.audit_log
    FOR EACH STATEMENT
    EXECUTE FUNCTION {SCHEMA}.prevent_audit_log_mutation();
