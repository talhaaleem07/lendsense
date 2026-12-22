# LendSense Monitoring Design (Day 24)

## 1. Overview

Day 24 adds lightweight, privacy-preserving operational monitoring for the single-worker Render API and the Vercel BFF, plus an offline PSI drift baseline computed strictly from the frozen training distribution.

---

## 2. Request & Scoring Latency Ring Buffer (`api/monitoring.py`, `GET /admin/metrics`)

- **Storage:** Thread-safe in-memory `collections.deque(maxlen=2000)` inside `LatencyRingBuffer` (`api/monitoring.py`).
- **Scope & Limitations:**
  - **Per-process & ephemeral:** Stored in process RAM and cleared on container restart or deploy. Render free tier sleeps after ~15 minutes idle and wipes process memory.
  - **`/health` excluded:** Keeps warm/health-probe traffic from distorting application latency percentiles.
  - **No PII / no raw IDs:** Logs and buffered entries record only `route_template` (for example `/applications/{application_id}`), HTTP method, status code, latency (`ms`), `role` (never `officer_id`), and `cold_start` (`true` during the first `60 s` after process startup).
- **Endpoint (`GET /admin/metrics`, `admin` role only):**
  - Returns `process_started_at`, `uptime_seconds`, `buffer_capacity` (`2000`), `buffer_size`, `rate_limited_429_count`, `resident_memory_mb` (parsed from `/proc/self/status` `VmRSS` on Linux; `null` on Windows/macOS), `per_process_note`, per-route `count`, `error_rate`, `p50_ms`, `p95_ms`, `p99_ms`, and `scoring` node/total duration percentiles extracted from `score_run` audit payloads.

---

## 3. Daily Scoring Cap (`daily_usage` table, `DAILY_SCORE_LIMIT`)

- **Migration `002_monitoring.sql`:** Adds `{DB_SCHEMA}.daily_usage(day date primary key, score_runs integer not null check (score_runs >= 0), updated_at timestamptz not null)`.
- **Atomic Enforcement:** Inside `claim_for_scoring(..., daily_limit=...)`, Postgres atomically increments `score_runs` only when `score_runs < daily_limit` (using `ON CONFLICT (day) DO UPDATE ... WHERE daily_usage.score_runs < %s`).
- **Cap Behaviour:**
  - When `score_runs >= DAILY_SCORE_LIMIT` (default `100`; `0` disables), `POST /applications/{id}/score` returns `HTTP 429` with error code `daily_quota_reached`, leaves application status unchanged, and records a `daily_cap_hit` audit event once per UTC day.
  - Cached scoring results (`X-Cache: hit`) are exempt and still return `200`.
  - `purge-demo-data` clears `drift_observations` but preserves `daily_usage` so demo resets cannot bypass the daily LLM quota.

---

## 4. Population Stability Index (PSI) Drift Monitor

### 4.1 Offline Training Reference (`src/make_drift_reference.py`)
- Reads **only** `data/features_train.parquet` (training rows only; never `data/test.parquet` or `data/features_test.parquet`) and `models/oof_xgb_calibrated.npy` (`n_rows = 261,384`).
- Outputs aggregate bin edges and training proportions only (zero applicant rows or IDs) to `models/drift_reference.json` and `artifacts/drift_reference.json`, registered in `artifacts/manifest.json`.
- **Monitored Features (16 total):** The 15 numeric model inputs mapped from demo/form inputs in `agent/params.py` (`AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `DAYS_EMPLOYED`, `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`, `AMT_REQ_CREDIT_BUREAU_YEAR`, `OWN_CAR_AGE`, `CNT_FAM_MEMBERS`, `INCOME_TO_CREDIT`, `ANNUITY_TO_INCOME`, `CREDIT_TO_GOODS`, `EMPLOYED_TO_AGE`) plus `calibrated_probability`.
- **Binning:** 10 quantile bins on non-missing training values (de-duplicated bin edges) plus an explicit `__MISSING__` bucket when training missingness > 0.

### 4.2 Policy R-11.1 Thresholds & Minimum Sample Guard
- Per `policy/lending_policy.md` Section 11 (`R-11.1`):
  - `ok`: `PSI < 0.10`
  - `watch`: `0.10 <= PSI < 0.25`
  - `alert`: `PSI >= 0.25`
- **Minimum Sample Guard:** `DRIFT_MIN_SAMPLES` (default `20`). Below `20` observations, `GET /admin/drift` returns `status: "insufficient_data"` without firing false PSI alerts.
- **Missing Reference:** If `drift_reference.json` is absent in `MODEL_DIR`, `GET /admin/drift` returns `status: "reference_unavailable"` cleanly rather than crashing startup.
- **Demo Caveat:** Always returned in `GET /admin/drift` (`demo_caveat`): demo applicants supply only a subset of the 205 model features and come from fictional scenarios, so PSI against the 261,384-row Home Credit training set is expected to show high divergence (see `reports/drift_demo.md`).
