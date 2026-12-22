LendSense is a historical portfolio prototype built on the public Home Credit dataset. It is not validated for real-world credit decisions and must not be used to approve, price or reject actual loans. Final decisions stay with a human.

# LendSense

An AI-assisted loan underwriting prototype that verifies applicant documents, predicts calibrated default risk, checks lending policies via RAG, and drafts decision memos for human loan officers.

## Progress Log

- **Day 1:** Initialized repository structure, environment, and Home Credit dataset.

- **Day 2:** Completed leak-free EDA (`notebooks/01_eda.ipynb`, `reports/eda_findings.md`, 9 plots) on the 85% train split (261,384 rows) — verified 8.07% default rate (PR-AUC baseline 0.0807), 17.94% `DAYS_EMPLOYED = 365243` sentinel (100% `ORGANIZATION_TYPE == 'XNA'`), bidirectional missingness signals, `TERM` contract-regime jump, and age/gender proxy correlations.

- **Day 3:** Implemented stateless cleaning and deterministic 85/15 stratified split (`src/data.py`, `tests/test_data.py`, `reports/day3_split_summary.md`).

- **Day 4:** Added stateless ratio features (`src/features.py`) and 5-fold CV Logistic Regression baseline (`src/baseline.py`, `C=0.1`, mean CV ROC-AUC `0.7454 +/- 0.0036`, PR-AUC `0.2246 +/- 0.0073`, MLflow + `models/cv_folds.npy`, `models/oof_logreg.npy`).

- **Day 5:** Built chunked credit-bureau & `bureau_balance` features (`src/features.py`, `data/bureau_features.parquet`, `29` `BU_*` cols, `85.66%` train coverage); Logistic Regression + bureau (`C=0.1`) improved CV ROC-AUC `+0.0049` (`0.7503 +/- 0.0031`) and PR-AUC `+0.0066` (`0.2312 +/- 0.0079`).

- **Day 6:** Built chunked PA/INS/POS/CC aggregations (`src/features.py`, `src/build_features.py`, `57` new features -> `212` total cols in `data/features_train.parquet` & `data/features_test.parquet`); Logistic Regression + all tables (`C=0.1`) reached CV ROC-AUC `0.7693 +/- 0.0034` (`+0.0191` vs. Day 5) and PR-AUC `0.2532 +/- 0.0071` (`+0.0220`).

- **Phase 1 Audit:** Ran 24-check gate audit (`src/audit_phase1.py`, `reports/phase1_audit.md`, 4 OOF plots `20_..23_`) — 

**GO for Phase 2** (`19 PASS`, `5 WARN`, `0 FAIL`; permutation ROC-AUC `0.5034`, Day 6 OOF ROC-AUC `0.7693`, PR-AUC `0.2528`, Brier `0.06727`, ECE `0.00245`, `17/17` pytest passing; flagged `.gitignore` UTF-8 BOM on `data/`).

- **Day 7:** Trained 5-fold CV XGBoost (`src/xgb_cv.py`, `tree_method="hist"`, clean 90/10 inner early stopping, `models/categories.json`) on `data/features_train.parquet` (205 features: 192 `float32` + 13 `category`), reaching CV ROC-AUC `0.7856 +/- 0.0040` (`+0.0163` vs. Day 6 LR) and PR-AUC `0.2772 +/- 0.0083` (`+0.0240`), mean `best_iteration=1391.2` (median `1360.0`), plus `reports/xgb_feature_importance.png`, MLflow (`lendsense-day7-xgb`), and `tests/test_xgb_cv.py`.

- **Day 8:** Ran resumable 40-trial Optuna tuning (`src/tune_xgb.py`, `models/optuna_day8.db`, `30` complete / `10` pruned, `lr=0.1` folds `0–2` best `+0.0016`) and full 5-fold `lr=0.02` re-fit (`XGBoost (tuned)` CV ROC-AUC `0.7861 +/- 0.0040`, PR-AUC `0.2775 +/- 0.0089`, honest untouched folds `3–4` ROC-AUC delta `+0.0004` / PR-AUC `-0.0004`, mean `best_iteration=1676.2`), logged to MLflow (`lendsense-day8-optuna`), plots `reports/optuna_*.png`, and `tests/test_tune_xgb.py`.

- **Day 9:** Trained 5-fold CV PyTorch Tabular MLP (`src/mlp_cv.py`, `512->256->128->1` + 13 embeddings, strictly fold-inside winsorization/log/median/scaler, resumable `models/mlp_fold_*.npz`) on `data/features_train.parquet` reaching CV ROC-AUC `0.7685 +/- 0.0046` and PR-AUC `0.2560 +/- 0.0095` (`-0.0176` ROC-AUC vs. tuned XGBoost; `0.7/0.3` informational blend `0.7851`), logged to MLflow (`lendsense-day9-mlp`), plus `tests/test_mlp_cv.py`.

- **Day 10:** Ran cross-validated probability calibration (`src/calibration.py`, Isotonic chosen over Platt, ECE `0.00252 -> 0.00047`, saved `models/calibrator_isotonic.joblib`) and cost-based 3-zone underwriting policy (`src/policy.py`, `t_low=0.1320`, `t_high=0.2902`, `15%` review cap, honest CV cost `0.2833`/app vs. `0.3222` CV single cutoff, sensitivity analysis `reports/policy_sensitivity.csv`, plots `reports/30_*.png`–`33_*.png`), plus `tests/test_calibration.py`.

- **Day 11:** Trained 100%-train final models (`src/final_model.py`, official tuned XGBoost `1,677` trees + secondary LR & MLP), froze SHA-256 hashes & protocol (`src/final_eval.py --freeze`), evaluated locked `data/features_test.parquet` (`46,127` rows) **exactly once** (`models/.test_evaluated`: raw Test ROC-AUC `0.7897` `[0.7827, 0.7969]`, PR-AUC `0.2945`, 3-zone cost `0.27563`/app, `+0.91` CV stds, `0` red flags; LR `0.7731`, MLP `0.7698`), computed native XGBoost SHAP explanations & synthetic walkthrough (`src/explain.py`), plus `tests/test_final.py`.

- **Day 12:** Completed subgroup fairness & proxy audit on calibrated train OOF predictions (`src/fairness.py`, `reports/fairness_report.md`, `models/fairness_summary.json`, plots `reports/50_..54_*.png`; held-out test untouched, no model changes) — gender approval gap `-7.72 pp` (`M` vs. `F`, DIR `0.908`), age approval spread `28.24 pp` (`under 30` `65.00%` to `60+` `93.25%`), within-group `ECE_ew` `0.0026–0.0088`, and 3-fold proxy OOF ROC-AUCs `0.8961` (gender) and `0.9620` (`age < 30`) from non-sensitive inputs, plus `tests/test_fairness.py`.

- **Phase 2 audit:** Executed 23-check Phase 2 gate audit (`src/audit_phase2.py`, `reports/phase2_audit.md`, `reports/claims_ledger.md`, plots `reports/60_..61_*.png`; held-out test files never loaded) — **GO (with minor documentation remediation)** (`22 PASS`, `1 WARN`, `0 FAIL`: independent CV/calibration/fairness recomputations matched `< 1e-4` / `< 1e-6`, Fold-0 permutation ROC-AUC `0.5055`, SHA-256 frozen hashes `8/8`, `50/50` pytest passing; flagged missing explicit non-lending portfolio disclaimer in `README.md` / `results.md`).

- **Day 13:** Generated 100% synthetic GenAI evaluation corpus (`src/make_slips.py`, `SEED=42`, `demo/slips/slip_001.pdf`..`slip_100.pdf`, `demo/applications.json`, `demo/ground_truth.json`, `demo/README.md`, `reports/demo_corpus_summary.md`) across 8 labels (`60` clean, `8` income_inflated, `5` each employer/name/stale/arithmetic/missing, `7` prompt_injection), stratified `60 dev / 40 eval`, 3 PDF layouts (`34` table, `33` key_value, `33` compact_paragraph), and `89/89` pytest passing (`39/39` new tests in `tests/test_make_slips.py`, zero Home Credit / `data/` usage).

- **Day 14:** Built and evaluated Gemini salary-slip extraction pipeline (`src/llm.py`, `src/extract.py`, `src/eval_extraction.py`, `tests/test_extract.py`) on the fictional `demo/slips/` corpus using `gemini-3.5-flash-lite` (`PROMPT_V1`, `--rpm 8`, disk cache `models/llm_cache/`, deterministic regex injection scanner): scored `100.00%` 4-core exact match on both `dev` (`60/60`, `0/3` hallucinations, `4/4` injection recall, `0/56` FP) and single locked `eval` (`40/40`, `0/2` hallucinations, `3/3` injection recall, `0/37` FP, `models/.extraction_eval_done`), `reports/extraction_results.md`, `reports/70_..71_*.png`, and `115/115` pytest passing (`26/26` new tests, offline `FakeLLMClient`).

- **Day 15:** Authored fictional underwriting policy `v1.0` (`policy/lending_policy.md`, `policy/lending_policy.pdf` `7` pages, `11` sections, `56` rules, `3,256` words, `policy/README.md`) aligned with `models/policy_thresholds.json` (`13.2%` / `29.0%`) and all `7` verification flags; validated (`src/policy_docs.py`, `8/8` checks), embedded with `gemini-embedding-2` (`768` dims, L2-normalized) into Neon Postgres + `pgvector` HNSW table `policy_rules` (`src/policy_store.py`, idempotent re-ingest `0` re-embedded, `5/6` plausible in untuned smoke test), plus `tests/test_policy_docs.py` (`7/7` passing with `RUN_DB_TESTS=1` on temp table).

- **Day 16:** Built and pre-registered policy RAG evaluation (`policy/eval_questions.json` `30` questions, `reports/rag_protocol.md`, `src/rag.py`, `src/eval_rag.py`, `tests/test_rag.py`): compared `dense` (`hit@1=59.3%`, `hit@3=85.2%`, `hit@5=92.6%`, `MRR=0.7430`), `tfidf` (`hit@1=37.0%`, `hit@3=66.7%`, `hit@5=85.2%`, `MRR=0.5538`), and equal-weight RRF `hybrid` (`hit@1=66.7%`, `hit@3=85.2%`, `hit@5=92.6%`, `MRR=0.7634`; fixed both hidden-instruction misses `Q06` `#1` & `Q20` `#3`), with `hybrid` `gemini-3.5-flash-lite` answers reaching `100.0%` (`30/30`) citation validity, `88.9%` (`24/27`) gold-citation, `100.0%` (`3/3`) out-of-scope abstention, `11.1%` (`3/27`) false abstention, `1` unsupported-number flag (`Q03`), `reports/rag_results.md`, `reports/80_..81_*.png`, and `130/131` offline pytest (`1` DB test skipped when `RUN_DB_TESTS` unset).

- **Day 17:** Built the human-in-the-loop LangGraph underwriting agent (`extract -> verify -> score -> explain -> policy -> memo -> human_approval`) with SQLite checkpointing, four-eyes review, append-only audit logs, deterministic `verify` evaluation (`60/60` dev, `40/40` eval), and `6` end-to-end smoke runs (`146 passed, 1 skipped`). See `reports/agent_design.md` and `reports/agent_smoke_runs.md`.

- **Day 18:** Executed pre-registered 20-case adversarial & edge-case QA (`src/make_adversarial.py`, `agent/eval_agent.py`, `demo/agent_cases.json` frozen before runs): invariants `I1`–`I8` held `20/20` (`100%`) across both runs; `first_run` scored `19/20` exposing silent LLM stripping of injected suffixes on `CASE-15` (`Employee Name:`), fixed generally via raw labeled-line identity cross-checking in `agent/nodes.py` to achieve `20/20` `post_fix` (`2/6` regex scanner detection vs. `6/6` invariant safety; `reports/agent_test_results.md`, `reports/agent_test_log.md`, `reports/90_agent_test_summary.png`, `tests/test_adversarial.py`).

- **Day 18b:** Executed controlled policy amendment (`v1.0 -> v1.1`) clarifying only rule `R-4.2` for slips older than 3 months (`policy/lending_policy.md`, regenerated `7`-page `policy/lending_policy.pdf`, updated `policy/README.md`, `reports/policy_summary.md`, `reports/agent_design.md`; `policy_docs --validate` `8/8` pass, incremental `--ingest` `1` re-embedded / `55` unchanged / `0` deleted) without touching frozen Day 16 `v1.0` results or model/dataset artifacts; exploratory RAG re-run on `v1.1` (`reports/rag_results_policy_v1_1_exploratory.md`) showed unchanged `dense`/`hybrid` retrieval/answer headlines (`hit@1=66.7%`, `hit@3=85.2%`, `hit@5=92.6%`, `MRR=0.7634`) and symmetric `1`-rank noise (`Q11` `#2->#3`, `Q25` `#3->#2`).

- **Phase 3 Audit:** Executed 32-check Phase 3 gate audit (`src/audit_phase3.py`, `reports/phase3_audit.md`, `reports/claims_ledger_phase3.md`; offline LLM cache + read-only Neon `SELECT`s only) — **GO FOR PHASE 4 (WITH DAY 19 DECISIONS NOTED)** (`30 PASS`, `2 WARN`, `0 FAIL`: recomputed Day 13–18b metrics matched saved JSONs/docs, decoupled `agent/inference.py` reduced cold peak RSS from `513.9 MB` to `~291 MB` with training packages blocked, pinned `requirements.txt` / `requirements-api.txt` / `.env.example`, `159 passed, 1 skipped` offline pytest, flagged Neon connection pooling `~2.2–2.8s -> ~0.10–0.14s` and `api_uploads/` `.gitignore` / `UPLOAD_DIR` decisions for Day 19).

- **Day 19:** Built the local FastAPI underwriting service (`api/config.py`, `api/schemas.py`, `api/errors.py`, `api/repository.py`, `api/db.py`, `api/deps.py`, `api/main.py`, `api/export_openapi.py`, `api/smoke.py`) exposing `/health`, `/applications`, `/documents`, `/score`, `/review`, and `/decision` with SHA-256 frozen-artifact startup verification, Neon `psycopg_pool` pooling (`3744.4 ms` fresh vs. `408.2 ms` pooled median), single-worker `CHECKPOINT_BACKEND=sqlite` guard, strict `DEMO_MODE` PDF upload validation (`register_allowed_slip_dir`), `reports/openapi.json`, `reports/api_design.md`, and `reports/api_smoke.md` (`11.819 s` startup, `279.9 MB` peak RSS, `14/14` offline API tests passing).

- **Day 20:** Upgraded the FastAPI service to deployable ephemeral-disk Postgres persistence (`api/migrations/001_init.sql`, `api/migrations_runner.py`, `PostgresRepository`, `bytea` document storage + transient `api/storage.py` temp files, PgBouncer-safe `SchemaPostgresSaver`), officer authentication (`hashlib.scrypt`, HS256 PyJWT + `revoked_tokens`, DB lockout), policy-derived RBAC (`officer`/`senior_officer`/`admin`, `DecisionRequest.officer_id` removed), bounded sliding-window rate limiting (`api/ratelimit.py`), tamper-evident SHA-256 `audit_log` with append-only DB trigger, and `python -m api.manage` CLI; documented in `reports/db_schema.md`, `reports/security_design.md`, `reports/api_smoke_day20.md` (`281.5 MB` peak RSS, crash-restart durability + `seq=2` tamper detection verified), and `reports/openapi.json`.

- **Day 21:** Built Part 1 of the Next.js 16 officer portal & BFF (`web/`, `reports/ui_design.md`, `web/README.md`) alongside small API additions A1–A3 (`POST /applications/{id}/score?wait=false` async `202` + stale-claim recovery, enriched `GET /applications` list summaries, cached `GET /policy/rules`, updated `reports/openapi.json` & `reports/api_design.md`): JWT stored solely in `HttpOnly; SameSite=Strict` cookie (`lendsense_session`) behind allow-listed BFF proxy routes, CSRF headers, per-request CSP nonces (`web/src/proxy.ts`), `ServerWaking` cold-start recovery, `/login`, `/applications`, OpenAPI-synced `/applications/new` (`6` demo presets + slips), and `/applications/[id]` PDF upload + 2s visibility-aware scoring polling (`23/23` Vitest UI/BFF/a11y tests, `188` offline + `4` Postgres Python tests, and `16/16` live BFF checks on temp schema passing).

- **Day 22:** Completed Part 2 of the Next.js officer portal (`Review` tab with SVG risk bar, verification table, top-5 factor bars, separated policy citations + lazy `RuleDetailDialog`, plain-text memo, four-eyes `DecisionPanel`, `Audit` timeline tab, `/admin` audit-chain verification, print CSS), added `python -m api.dev` + additive `verification_checks`/`rule_reasons` (`reports/openapi.json`), authored `web/e2e/e1..e4*.spec.ts` (`@playwright/test@1.66.1`, Chromium download blocked by CDN), and verified `32/32` Vitest tests (`6` `axe-core` suites), full Python offline/DB suites, and real-stack E1–E4 BFF flows on a temporary Neon schema (`reports/e2e_report.md`).

- **Day 22b:** Configured Playwright to use the pre-installed Microsoft Edge (`159.0.4402.55`) via `E2E_BROWSER_CHANNEL` (`msedge` default, `chrome` fallback; no browser download required), fixed 2 real UI recovery/polling issues uncovered by the browser (`SsrWakingRecovery.tsx` initial-probe refresh and `ApplicationDetailView.tsx` in-flight poll + transient-503 guard with a Vitest regression test -> `33/33`), passed all 4 real-stack Edge E2E specs (`7.5 m` in temporary schema `smoke_d0ba5b1cbc15`), and captured all 14 verified screenshots in `reports/ui/` (`reports/e2e_report.md`).

- **Day 23:** Added offline test network guard (`tests/conftest.py`), Ruff config (`ruff.toml`, `0` errors on `api/` & `tests/`), coverage & matrix reports (`reports/coverage_summary.md`, `reports/test_matrix.md`), `artifacts/` bundle (`manifest.json` + `MODEL_DIR` parity tests), multi-stage `Dockerfile` / `web/Dockerfile` / `.dockerignore` / local-trial `docker-compose.yml`, repository hygiene & `pip-audit` (`scripts/ci_hygiene.py`), and GitHub Actions CI (`.github/workflows/ci.yml`, `actionlint` clean); Docker build validated statically (no local Docker daemon).
- **Day 24:** Hardened deployment & monitoring (`render.yaml`, `web/vercel.json`, `.github/workflows/keepwarm.yml`, `api/artifacts_fetch.py` private GitHub Release Option B, `X-Gateway-Key` + `X-Client-IP` BFF protection, `150 s` `ServerWaking`, migration `002_monitoring.sql`, `DAILY_SCORE_LIMIT`, `GET /admin/metrics`, `src/make_drift_reference.py` + `GET /admin/drift`, `reports/drift_demo.md`, `reports/monitoring_design.md`, `reports/deploy_runbook.md`, and `scripts/post_deploy_check.py`).

## Known Limitations

- Clean digital synthetic salary-slip PDFs (`100` Day 13 slips) represent an upper bound for extraction (`100.00%`); scanned documents, noisy OCR, tilted phone photos, and handwritten slips remain untested.
- Prompt-injection regex defense fired on `7/7` Day 13 templates (`0/93` FP) and only `2/6` new adversarial evasions (`0/20` FP); it is a defense-in-depth heuristic while safety depends on schema isolation and human review invariants.
- Deterministic `verify` evaluation (`60/60` dev, `40/40` eval) tests rule implementation against author-designed synthetic labels where extraction was already clean—not real-world accuracy.
- Demo applicants provide only `~13` of `205` model features (the rest are `NaN`), so demo risk scores (`17` low, `65` medium, `18` high) pull toward the review zone and demonstrate the pipeline rather than real applicant risk.
- The `30`-question RAG evaluation set (`27` in-scope, `5` multi-rule, `4` Roman Urdu) carries wide Wilson confidence intervals (`66.7%` hybrid Hit@1 [`47.8%`, `81.4%`]); `hybrid` vs. `dense` deltas are within small-sample noise, and Day 16 `v1.0` results remain frozen as the official baseline.
- Fictional policy `v1.1` retains `4` documented ambiguities for future `v1.2` resolution (`R-4.5` under-declared income asymmetry, `R-3.2` vs. `R-10.3` escalation precedence, implicit `months_old < 0` future-dated slip text, and strict `>` vs. `>=` boundary in `R-8.3`).
- Adversarial QA (`19/20` first run, `20/20` post-fix) rests on `20` author-written test scenarios on a single free-tier Gemini model (`gemini-3.5-flash-lite`) and proves zero formal security guarantee.
- Operational serving uses free-tier Gemini API rate limits/quotas and a single-process SQLite checkpointer (`models/agent_checkpoints.sqlite`), requiring `PostgresSaver` (or strict single-worker serialization) and `psycopg` connection pooling before multi-worker production scaling.
- LendSense is not validated for real-world credit underwriting and must not be used to approve, price, or decline actual loans.

## How to Reproduce Phase 3

```powershell
# 1. Offline verification (no Gemini API key or Neon database required)
.\.venv\Scripts\python.exe -m src.make_slips
.\.venv\Scripts\python.exe -m src.policy_docs --validate
.\.venv\Scripts\python.exe -m agent.eval_verify --split dev
.\.venv\Scripts\python.exe -m pytest tests/ -q

# 2. Online / Neon + cached audit checks (requires .env with GEMINI_API_KEY and DATABASE_URL)
.\.venv\Scripts\python.exe -m src.audit_phase3
```

Note: Frozen Day 14 extraction (`models/.extraction_eval_done`), Day 16 official `v1.0` RAG (`reports/rag_results.json`), Day 17 verify (`models/.verify_eval_done`), and Day 18 adversarial QA locks (`models/.agent_tests_frozen`) must not be re-run without clearing explicit audit locks; `audit_phase3.py` replays cached embeddings and saved results without spending LLM quota.

## Run It Locally (Day 20 API Service)

> **Demo Prototype Only (`DEMO_MODE=true`):** Serves strictly synthetic demo applications and documents (`"SYNTHETIC DOCUMENT - DEMO ONLY"`). Passwords are created interactively via `getpass` using `python -m api.manage` and never passed as CLI arguments or env vars. Run with `--workers 1` when using SQLite (`CHECKPOINT_BACKEND=postgres` supports Postgres persistence across restarts).

1. **Required / Supported Environment Variables** (see `.env.example`, never commit `.env`):
   - Secrets & DB: `DATABASE_URL`, `GEMINI_API_KEY`, `JWT_SECRET` (minimum `32` characters)
   - Backends & Storage: `DB_SCHEMA` (default `app`), `REPOSITORY_BACKEND` (`postgres`), `CHECKPOINT_BACKEND` (`postgres`), `DEMO_MODE` (`true`), `UPLOAD_DIR` (`api_uploads`)
   - Auth & Limits: `JWT_TTL_MINUTES` (`30`), `TRUST_PROXY` (`false`), `DOCS_ENABLED` (`true`), `CORS_ORIGINS`, `MAX_CONCURRENT_SCORING` (`2`), `RATE_LIMIT_LOGIN_PER_MIN` (`5`), `RATE_LIMIT_UNAUTH_PER_MIN` (`30`), `RATE_LIMIT_AUTH_PER_MIN` (`120`), `RATE_LIMIT_SCORE_PER_MIN` (`6`), `RATE_LIMIT_UPLOAD_PER_MIN` (`10`)

2. **Initialize Schema, Create an Officer, and Start Uvicorn:**

```powershell
# 1. Apply Postgres schema migrations and LangGraph checkpointer tables inside DB_SCHEMA
.\.venv\Scripts\python.exe -m api.manage migrate

# 2. Create an officer account interactively (prompts password cleanly via getpass)
.\.venv\Scripts\python.exe -m api.manage create-officer --username officer1 --role officer

# 3. Start the API server (--workers 1 required for sqlite; recommended two-terminal dev launcher)
.\.venv\Scripts\python.exe -m api.dev

# 4. In a second terminal, start the Next.js officer web UI (web/.env.local: API_BASE_URL=http://127.0.0.1:8000)
# cd web ; npm run dev   # -> http://127.0.0.1:3000 (log in using an officer created in step 2)

# 5. Run live temporary-schema smoke test or export OpenAPI JSON
.\.venv\Scripts\python.exe -m api.smoke
.\.venv\Scripts\python.exe -m api.export_openapi
```

See [reports/db_schema.md](reports/db_schema.md), [reports/security_design.md](reports/security_design.md), [reports/api_design.md](reports/api_design.md), [reports/ui_design.md](reports/ui_design.md), [reports/e2e_report.md](reports/e2e_report.md), and [web/README.md](web/README.md) for schema contracts, threat model, role matrix, UI design, and two-terminal instructions.

## Screenshots

Captured from the real-stack Playwright (`msedge`) E2E run on a temporary Neon schema using strictly fictional demo applicants and documents (`reports/ui/`, 14 screenshots total; see [reports/e2e_report.md](reports/e2e_report.md)):

- [Applications List (`reports/ui/02_list.png`)](reports/ui/02_list.png)
- [Review Tab — Risk Gauge & Top-5 Factors (`reports/ui/05_review_risk_and_factors.png`)](reports/ui/05_review_risk_and_factors.png)
- [Four-Eyes Second Review (`reports/ui/10_second_review.png`)](reports/ui/10_second_review.png)
- [Audit Timeline (`reports/ui/11_audit_timeline.png`)](reports/ui/11_audit_timeline.png)

## Quality Gates and CI

<!-- TODO: Add CI status badge once pushed to GitHub: ![CI](https://github.com/<OWNER>/<REPO>/actions/workflows/ci.yml/badge.svg) -->

GitHub Actions (`.github/workflows/ci.yml`) runs 6 jobs on `pull_request` and `push` to `main` with `contents: read` and no repository secrets:

- **`python-api`:** Installs `requirements-api.txt` + `requirements-dev.txt`, enforces `ruff check api tests`, runs offline API/agent/extract/RAG/security tests under the `tests/conftest.py` non-loopback network guard, and uploads `htmlcov/`.
- **`python-ml`:** Installs `requirements.txt` (CPU PyTorch) and runs synthetic ML/data/feature/calibration/fairness tests (real-data tests skip cleanly when `data/` is absent).
- **`db-tests`:** Spins up `pgvector/pgvector:pg16`, sets `RUN_DB_TESTS=1`, and runs `test_repository_contract.py` + `test_policy_docs.py` DB tests.
- **`web`:** Uses `web/.nvmrc` (`24`), runs `npm ci`, `npm run lint`, `npm run typecheck`, `npm test`, `npm run build`, and `npm audit --omit=dev --audit-level=high`.
- **`docker`:** Builds `Dockerfile` and `web/Dockerfile` without pushing and probes `/health` on the API container (`ALLOW_DEGRADED=1`, memory backends). Automatically skips if `artifacts/manifest.json` is not committed.
- **`hygiene`:** Runs `python scripts/ci_hygiene.py --with-pip-audit` (checks forbidden tracked paths, `>5 MB` files, secret regexes, `.gitignore` BOM, and fixable CVEs in `requirements-api.txt`).

**Not covered by CI:** Live Gemini calls, Neon Postgres specifics, and browser Playwright E2E (`cd web && npm run e2e`) are excluded from CI and run locally against a temporary schema.

Run locally:

```powershell
.\.venv\Scripts\ruff.exe check api tests
.\.venv\Scripts\python.exe -m pytest tests/ -q
.\.venv\Scripts\python.exe scripts\ci_hygiene.py --with-pip-audit
cd web ; npm run lint ; npm run typecheck ; npm test ; npm run build
```

## Model Artifacts (`artifacts/` & `MODEL_DIR`)

The five frozen inference files (`xgb_final.json`, `final_model_meta.json`, `calibrator_isotonic.joblib`, `policy_thresholds.json`, `categories.json`) are copied into `artifacts/` with `artifacts/manifest.json` (SHA-256 digests sourced from `models/frozen_hashes.json`). They contain no applicant rows. Setting `MODEL_DIR=/app/artifacts` switches the API from `models/` + `frozen_hashes.json` to `MODEL_DIR` + `MODEL_DIR/manifest.json`. See `artifacts/README.md` before deciding whether to commit `artifacts/` to a remote repository.

## Docker (Local Trial Only)

- **API image (`Dockerfile`):** Multi-stage `python:3.11-slim`, installs `requirements-api.txt` only, runs as non-root `appuser` with `MODEL_DIR=/app/artifacts` and single-worker `uvicorn` binding `0.0.0.0:$PORT`.
- **Web image (`web/Dockerfile`):** Multi-stage `node:24-slim` using Next.js `output: "standalone"` as non-root `nextjs`.

```bash
docker build -t lendsense-api .
docker run --rm -p 127.0.0.1:8000:8000 -e ALLOW_DEGRADED=1 -e REPOSITORY_BACKEND=memory -e CHECKPOINT_BACKEND=memory -e JWT_SECRET=replace-with-32-plus-char-local-test-secret lendsense-api
# Full local stack trial (reads credentials from local .env):
docker compose up --build
```

## Deployment & Live Demo (Day 24)

- **Architecture:** Vercel Singapore (`sin1`, Next.js BFF in `web/vercel.json`) → Render Singapore free-tier Docker API (`render.yaml`, single worker, `X-Gateway-Key` + `X-Client-IP`) → Neon Singapore Postgres (`app` schema + `public.policy_rules`), with private GitHub Release model artifacts fetched at startup (`api/artifacts_fetch.py`).
- **Live Demo URL:** _Not yet deployed — see [reports/deploy_runbook.md](reports/deploy_runbook.md) for the step-by-step Neon/Render/Vercel setup and [scripts/post_deploy_check.py](scripts/post_deploy_check.py) for post-deploy verification._
- **Monitoring & Drift:** See [reports/monitoring_design.md](reports/monitoring_design.md) and [reports/drift_demo.md](reports/drift_demo.md).
