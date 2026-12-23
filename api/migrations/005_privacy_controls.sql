-- LendSense P2b additive migration: encryption at rest, retention purge, case assignment, and coverage gate.

ALTER TABLE {SCHEMA}.documents
    ADD COLUMN IF NOT EXISTS enc_key_id TEXT,
    ADD COLUMN IF NOT EXISTS enc_nonce BYTEA,
    ADD COLUMN IF NOT EXISTS enc_tag BYTEA,
    ADD COLUMN IF NOT EXISTS content_purged_at TIMESTAMPTZ;

-- Allow content to become empty (0 bytes) when purged by retention sweeper
DO $$
DECLARE
    r RECORD;
BEGIN
    FOR r IN
        SELECT conname
        FROM pg_constraint c
        JOIN pg_class t ON c.conrelid = t.oid
        JOIN pg_namespace n ON t.relnamespace = n.oid
        WHERE n.nspname = '{SCHEMA}'
          AND t.relname = 'documents'
          AND c.contype = 'c'
          AND pg_get_constraintdef(c.oid) LIKE '%octet_length(content)%'
    LOOP
        EXECUTE format('ALTER TABLE {SCHEMA}.documents DROP CONSTRAINT IF EXISTS %I', r.conname);
    END LOOP;
END $$;

ALTER TABLE {SCHEMA}.documents
    ADD CONSTRAINT chk_{SCHEMA}_documents_content_len CHECK (octet_length(content) >= 0 AND octet_length(content) <= 52428800);

ALTER TABLE {SCHEMA}.applications
    ADD COLUMN IF NOT EXISTS assigned_to TEXT REFERENCES {SCHEMA}.officers(id);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_applications_assigned_to
    ON {SCHEMA}.applications (assigned_to);

ALTER TABLE {SCHEMA}.score_results
    ADD COLUMN IF NOT EXISTS input_coverage DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS score_status TEXT NOT NULL DEFAULT 'scored';
