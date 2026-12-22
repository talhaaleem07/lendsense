# LendSense Test Matrix (`tests/`)

Total collected Python tests (`pytest tests/ --collect-only -q`): **198** across **19** files (plus **33** offline Vitest tests in `web/src/test/` and **4** Playwright E2E specs in `web/e2e/`).

All offline Python tests run under the session-level non-loopback network guard in `tests/conftest.py` (`RUN_DB_TESTS` and `RUN_LIVE_TESTS` unset).

| Roadmap Area | Test File | Collected Tests | Needs `RUN_DB_TESTS=1` | CI Job |
|---|---|---|---|---|
| Data cleaning & split | `tests/test_data.py` | 9 | No | `python-ml` |
| Feature engineering | `tests/test_features.py` | 8 | No | `python-ml` |
| XGBoost 5-fold CV & baselines | `tests/test_xgb_cv.py` | 5 | No | `python-ml` |
| PyTorch MLP CV | `tests/test_mlp_cv.py` | 6 | No | `python-ml` |
| Optuna XGBoost tuning | `tests/test_tune_xgb.py` | 4 | No | `python-ml` |
| Isotonic calibration & policy thresholds | `tests/test_calibration.py` | 6 | No | `python-ml` |
| Final held-out model & SHAP | `tests/test_final.py` | 6 | No | `python-ml` |
| Fairness subgroup & proxy audit | `tests/test_fairness.py` | 6 | No | `python-ml` |
| Phase 3 gate audit & frozen locks | `tests/test_phase3_audit.py` | 6 | No | `python-ml` |
| Synthetic slip corpus | `tests/test_make_slips.py` | 39 | No | `python-api` |
| Salary-slip extraction & path guard | `tests/test_extract.py` | 26 | No | `python-api` |
| Policy docs parsing & store | `tests/test_policy_docs.py` | 8 | Partial (DB-gated tests skip when unset) | `python-api`, `db-tests` |
| Policy RAG retrieval & grounding | `tests/test_rag.py` | 9 | No | `python-api` |
| LangGraph underwriting agent & memo | `tests/test_agent.py` | 16 | No | `python-api` |
| Adversarial & edge-case QA | `tests/test_adversarial.py` | 6 | No | `python-api` |
| FastAPI endpoints, pooling, launcher, async scoring | `tests/test_api.py` | 20 | No | `python-api` |
| Auth (scrypt/JWT), RBAC, rate limits, audit chain | `tests/test_security_day20.py` | 9 | No | `python-api` |
| Postgres repository contract, migrations, checkpointer | `tests/test_repository_contract.py` | 4 | Partial (2 Postgres tests require `RUN_DB_TESTS=1`; `memory` & `sqlite` run offline) | `db-tests` |
| Network guard, `MODEL_DIR` parity, manifest digests | `tests/test_day23_packaging_and_guards.py` | 5 | No | `python-api` |
| **Total (Python)** | **19 files** | **198** | **3 DB-gated tests (default skip offline)** | — |

## Web & E2E Suites (`web/`)

| Suite | Files | Tests | Mode | CI Job |
|---|---|---|---|---|
| Vitest + Testing Library + MSW + axe-core | `web/src/test/*.test.{ts,tsx}` (7 files) | 33 | Offline (MSW) | `web` |
| Playwright (`msedge`/`chrome` channel) | `web/e2e/e1..e4*.spec.ts` (4 files) | 4 | Live temp Neon schema + Gemini | Local only (not in CI) |
