# LendSense Offline Coverage Summary (Day 23)

Measured with `pytest tests/ -q --cov=api --cov=agent --cov=src.extract --cov=src.features --cov=src.llm --cov=src.policy_docs --cov=src.policy_store --cov=src.rag` under the offline network guard (`195 passed, 3 skipped` DB-gated tests). HTML report written outside git to `%TEMP%\lendsense_htmlcov`.

## Per-Package Summary

| Scope | Statements | Missed | Coverage | Notes |
|---|---:|---:|---:|---|
| `api/` | 3,804 | 1,299 | **65.85%** | Core HTTP handlers/auth/errors/schemas are 88–98%; `PostgresRepository`, `migrations_runner.py`, `manage.py`, and `smoke.py` require Neon / live runs. |
| `agent/` | 1,925 | 807 | **58.08%** | Runtime graph/nodes/memo/params/inference (`state`, `params`, `memo`, `graph`, `nodes`, `inference`) are **88.80%** (`1,018` stmts, `114` miss); `run_demo.py`, `smoke_runs.py`, and `eval_agent.py` pull the package average down. |
| `api/` + `agent/` combined | 5,729 | 2,106 | **63.24%** | **Informational only** (below 70% offline because `PostgresRepository` & CLI/live-smoke scripts are excluded from offline runs; no 70% `--cov-fail-under` gate added in CI). |
| Runtime `src/` (`extract`, `features`, `llm`, `policy_docs`, `policy_store`, `rag`) | 1,915 | 534 | **72.11%** | `src/extract.py` 95%, `src/features.py` 88%, `src/rag.py` 82%; `src/policy_store.py` 47% (Neon pgvector & Gemini embeddings). |
| **Total measured** | **7,644** | **2,640** | **65%** | — |

## 10 Least-Covered Files

| Rank | File | Statements | Cover | Honest Reason |
|---|---|---:|---:|---|
| 1 | `agent/run_demo.py` | 126 | 0% | Interactive CLI demo runner |
| 2 | `agent/smoke_runs.py` | 149 | 0% | Live Gemini/SQLite smoke harness |
| 3 | `api/smoke.py` | 372 | 0% | Live Neon/Gemini end-to-end API smoke script |
| 4 | `api/manage.py` | 132 | 17% | Interactive `getpass` + Neon CLI management commands |
| 5 | `agent/eval_agent.py` | 389 | 18% | Adversarial QA runner targeting live Gemini |
| 6 | `api/migrations_runner.py` | 67 | 21% | Postgres schema migration runner (covered when `RUN_DB_TESTS=1`) |
| 7 | `src/policy_store.py` | 462 | 47% | Live Gemini embedding client + Neon pgvector store |
| 8 | `api/repository.py` | 1,110 | 56% | `PostgresRepository` SQL paths covered under `RUN_DB_TESTS=1`, skipped offline |
| 9 | `agent/eval_verify.py` | 243 | 59% | Batch evaluation script for verification accuracy |
| 10 | `src/policy_docs.py` | 233 | 60% | Neon sync/hash helpers covered when `RUN_DB_TESTS=1` |
