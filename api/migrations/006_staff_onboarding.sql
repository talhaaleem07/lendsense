-- LendSense P3 additive migration: staff onboarding & password-reset tokens.

ALTER TABLE {SCHEMA}.officers
    ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('invited', 'active', 'disabled')),
    ADD COLUMN IF NOT EXISTS invited_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS last_login_at TIMESTAMPTZ;

UPDATE {SCHEMA}.officers
SET status = CASE WHEN active THEN 'active' ELSE 'disabled' END
WHERE status IS NULL OR (NOT active AND status = 'active');

CREATE TABLE IF NOT EXISTS {SCHEMA}.user_tokens (
    id TEXT PRIMARY KEY,
    officer_id TEXT NOT NULL REFERENCES {SCHEMA}.officers(id) ON DELETE CASCADE,
    purpose TEXT NOT NULL CHECK (purpose IN ('invite', 'reset')),
    token_hash TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    used_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_by TEXT
);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_user_tokens_hash
    ON {SCHEMA}.user_tokens (token_hash);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_user_tokens_officer_purpose
    ON {SCHEMA}.user_tokens (officer_id, purpose, created_at DESC);
