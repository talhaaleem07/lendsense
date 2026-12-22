-- LendSense Day 24 monitoring & daily quota tables inside target {SCHEMA} (never public)

CREATE TABLE IF NOT EXISTS {SCHEMA}.daily_usage (
    day DATE PRIMARY KEY,
    score_runs INT NOT NULL DEFAULT 0 CHECK (score_runs >= 0),
    cap_hit_audited BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS {SCHEMA}.drift_observations (
    seq BIGSERIAL NOT NULL,
    id TEXT PRIMARY KEY,
    application_id TEXT NOT NULL REFERENCES {SCHEMA}.applications(id) ON DELETE CASCADE,
    score_result_id TEXT NOT NULL REFERENCES {SCHEMA}.score_results(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    calibrated_probability DOUBLE PRECISION NOT NULL CHECK (calibrated_probability >= 0 AND calibrated_probability <= 1),
    zone TEXT NOT NULL CHECK (zone IN ('low', 'medium', 'high')),
    inputs JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_{SCHEMA}_drift_observations_created
    ON {SCHEMA}.drift_observations (created_at DESC, seq DESC);
