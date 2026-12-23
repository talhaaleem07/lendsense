-- LendSense P1 additive migration: email authentication, full_name, and password lifecycle
-- Safe for live schema: adds nullable/defaulted columns and drops NOT NULL on deprecated username.

ALTER TABLE {SCHEMA}.officers
    ADD COLUMN IF NOT EXISTS email TEXT,
    ADD COLUMN IF NOT EXISTS full_name TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS must_change_password BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS password_changed_at TIMESTAMPTZ;

ALTER TABLE {SCHEMA}.officers
    ALTER COLUMN username DROP NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS idx_{SCHEMA}_officers_email_lower
    ON {SCHEMA}.officers (lower(email))
    WHERE email IS NOT NULL;
