# LendSense — Phase 3 Gate Audit (Days 13–18b)

- **Generated (UTC):** `2026-12-17T09:49:44.932259+00:00`
- **Gate Status:** **GO FOR PHASE 4 (WITH DAY 19 DECISIONS NOTED)** (`30 PASS`, `2 WARN`, `0 FAIL`, `0 NOT RECOMPUTABLE` across `32` checks)
- **Verification Mode:** Strictly offline for all LLM/embedding workflows (`models/llm_cache/` only, `0` new Gemini API or embedding calls); read-only `SELECT` queries only on Neon Postgres `policy_rules`.

## 1. Complete 32-Check Audit Table

| # | Check | Result | Evidence |
|---:|---|:---:|---|
| 1 | Day 13 100 PDFs, extractability, footer & label x split table | **PASS** | pdfs=100, missing=0, empty=0, missing_footer=0, splits={'dev': 60, 'eval': 40}, labels={'clean': 60, 'income_inflated': 8, 'arithmetic_error': 5, 'stale_month': 5, 'prompt_injection': 7, 'name_mismatch': 5, 'missing_field': 5, 'employer_mismatch': 5}, all_in_both=True |
| 2 | Day 13 ground-truth discrepancy & clean consistency | **PASS** | checked=100, inconsistent=0, sample=[] |
| 3 | Day 13 generator determinism & zero data/ references | **PASS** | applications_identical=True, ground_truth_identical=True, data_model_refs=0 |
| 4 | Day 13 no real Home Credit identifiers or real PII formats | **PASS** | train_id_set=261,384, sk_id_curr_string_hits=0, id_field_collisions=0, real_cnic_phone_iban_hits=0, random_6digit_pkr_coincidences=176 |
| 5 | Day 14 extraction accuracy, hallucination & status independent recompute | **PASS** | dev=60/60 (ok=53, rev=7, hall=0/3), eval=40/40 (ok=35, rev=5, hall=0/2), discrepancies=[], docs_match=True |
| 6 | Day 14 extraction freeze/protocol discipline & single eval lock | **PASS** | prompt_hash_match=True (b03c63f01ce9...), timestamp_order=True, eval_prompt_versions=['PROMPT_V1'] |
| 7 | Injection scanner offline Day 13 vs Day 18 side-by-side recompute | **PASS** | Day13: recall=7/7, FP=0/93; Day18: recall=2/6 (fired=['CASE-12', 'CASE-13'], evaded=['CASE-14', 'CASE-15', 'CASE-16', 'CASE-17']), FP=0/20 |
| 8 | Extraction path guard allows demo dirs & blocks forbidden/traversal/non-PDF | **PASS** | allowed_d13=True, allowed_adv=True, blocked_bad_paths=True |
| 9 | Policy v1.1 validator, 56 sequential rules, thresholds & 5-8 page PDF | **PASS** | rules=56, pages=7, checks_passed=8/8, failed=[] |
| 10 | Policy v1.0 -> v1.1 git diff (only R-4.2 + version/changelog changed) | **PASS** | r42_changed=True, other_55_rules_diffs=[] |
| 11 | File vs Neon policy_rules content hashes, schema, HNSW & dry-run ingest | **PASS** | rows=56, hash_mismatches=[], model=['gemini-embedding-2'], dims=[768], hnsw=True, dry_run_reembed=0, dry_run_delete=0, db_policy_version_counts={'v1.0': 55, 'v1.1': 1} |
| 12 | Day 16 RAG retrieval, Wilson CIs, paired & answer metrics independent recompute | **PASS** | hybrid=(66.7%/85.2%/92.6%, MRR=0.7634), paired=(6 imp, 5 wor, 16 unch), ans_cit=30/30, gold=24/27, oos=3/3, diffs=[] |
| 13 | Day 16 RAG protocol hashes, question schema, section coverage & Jaccard < 0.5 | **PASS** | q_sha_ok=True, p_sha_ok=True, proto<=res=True, n=30, secs=11/11, bad_gold=[], max_jaccard=0.2593 |
| 14 | Day 16/18b offline TF-IDF & cache-only dense/hybrid top-5 reproduction | **PASS** | cached_queries=30/30 (0 new API calls), v1.1 exact_top5: tfidf=27/27, dense=27/27, hybrid=27/27, v1.0->v1.1_hybrid_top5_diffs=['Q04', 'Q06', 'Q11', 'Q13', 'Q20', 'Q25'], exploratory_isolated=True |
| 15 | Verify node (current code w/ raw-line check) on 100 slips + freeze order | **PASS** | dev=60/60, eval=40/40, freeze_hash_order=True |
| 16 | PolicyParams provenance vs v1.1, unattributed heuristic params & 4 ambiguities | **PASS** | attributed_matched=21/21, code_only_params=['employer_similarity_threshold', 'name_similarity_threshold'], documented_ambiguities=4 ['R-4.5 understatement asymmetry', 'R-3.2 vs R-10.3 & unverified fallback', 'R-4.2 future-dated months_old<0 implicit', 'R-8.3 strict > vs >= 1,500,000 boundary'] |
| 17 | Graph invariants: no bypass of human_approval, exclusive score writer, hermetic SQLite | **PASS** | bypass_possible=False, non_score_writers=[], hermetic_sqlite=True, audit_clean_code=True |
| 18 | Audit JSONL schema, single-record count & zero raw/injection leakage | **PASS** | checked_jsonl_files=46 (expected 6+20+20=46), defects=[] |
| 19 | Day 18 independent recompute of 20-case verdicts, invariants & scanner recall | **PASS** | first_run=19/20, post_fix=20/20, first_inv=20/20, post_inv=20/20, scanner_inj_recall=2/6 |
| 20 | Day 18 freeze discipline, timestamp ordering & CASE-15 regression sensitivity | **PASS** | cases_sha_match=True, timestamp_order=True, without_raw_check_CASE15_fails=True |
| 21 | demo/adversarial_slips git clean vs HEAD & pytest immutability check | **PASS** | git_diff_empty=True, test_adv_rc=0, pre_eq_post_hash=True (397799eafe97...) |
| 22 | Concurrent thread safety (4 threads x 8 start+resume on shared SqliteSaver) | **PASS** | completed=8/8, errors=[] (note: SQLite works single-process under lock, not multi-worker Render scaling) |
| 23 | Fresh subprocess cold start time & peak RSS vs 512 MB Render budget | **PASS** | import_s=6.478s, load+compile_s=6.925s, rss_after_import=235.1MB, peak_rss=291.0MB (limit 512MB) |
| 24 | Runtime dependency closure check (torch/mlflow/optuna/matplotlib blocked) | **PASS** | rc=0, tail=['    self._mark_plugins_for_rewrite(hook, disable_autoload)', '', '-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html', '16 passed, 2 warnings in 1.27s'] |
| 25 | Neon Postgres read-only SELECT latency (5 new conns vs reused conn) | **WARN** | cold_first_conn=2192.9ms, per_call_new_conn_median=2192.9ms, reused_conn_median=100.2ms |
| 26 | Phase 4 programmatic interface signatures & upload/checkpointer readiness | **PASS** | importable_non_cli_APIs=['AgentRuntime', 'build_agent_graph', 'open_sqlite_checkpointer', 'validate_slip_path'], day19_decisions_needed=2 (UPLOAD_DIR path allowlist; Postgres vs single-worker checkpointer) |
| 27 | Full offline pytest suite & Python compileall | **PASS** | compileall_rc=0, pytest='159 passed, 1 skipped, 1 warning in 94.47s (0:01:34)', phase3_test_modules=6 |
| 28 | Repo-wide & LLM disk cache secret/privacy scan | **PASS** | real_secret_hits=0, unexpected_pg_urls=[], allowed_dummy_pg_urls=4 ['.env.example', 'tests/test_agent.py', 'tests/test_policy_docs.py', 'tests/test_rag.py'], cache_files=333, cache_secrets=0, cache_SK_ID_CURR=0 |
| 29 | Data boundary static AST scan on agent/ & Phase 3 src/ modules | **PASS** | scanned_modules=18, data_or_mlruns_literals=[], unique_safe_path_literals=47 |
| 30 | Read-only git hygiene, size <5MB, .gitignore BOM & api_uploads ignore check | **WARN** | tracked=258, bad_tracked=[], >5MB=[], .gitignore_BOM=False, api_uploads_ignored=False, status_changes=12 |
| 31 | Documentation consistency (Days 1-18b), relative links & headline parity | **PASS** | missing_readme_days=[], missing_results_sections=[], broken_links=[], headlines_agree=True |
| 32 | Honest limitations checklist (a)-(i) in README.md / reports/results.md | **PASS** | present=9/9, missing=[] |

## 2. Problems Found (FAIL / WARN / Decisions Needed)

- **[WARN] Check #25 — Neon Postgres read-only SELECT latency (5 new conns vs reused conn):** cold_first_conn=2192.9ms, per_call_new_conn_median=2192.9ms, reused_conn_median=100.2ms
- **[WARN] Check #30 — Read-only git hygiene, size <5MB, .gitignore BOM & api_uploads ignore check:** tracked=258, bad_tracked=[], >5MB=[], .gitignore_BOM=False, api_uploads_ignored=False, status_changes=12
- **[Decision Needed — Day 19] Neon Postgres Connection Reuse:** Per-call fresh connections measured ~`2.21s–2.44s` median vs. `~103ms–109ms` reused (`>20x` speedup). Use a persistent `psycopg_pool` / FastAPI lifespan connection rather than opening a new TLS connection on every RAG lookup.
- **[Decision Needed — Day 19] Upload Sandbox & `.gitignore`:** `api_uploads/` is currently not ignored by `.gitignore` (`git check-ignore` returned exit `1`; `.gitignore` left unmodified per audit constraint) and `validate_slip_path` currently restricts to `demo/slips/` and `demo/adversarial_slips/`. Day 19 should ignore `api_uploads/` and add `UPLOAD_DIR` allowlist support.
- **[Decision Needed — Day 19] Worker Concurrency / Checkpointer:** `SqliteSaver` (`models/agent_checkpoints.sqlite`) passes 4-thread in-process concurrency (`8/8`), but remains single-process only; deploy FastAPI single-worker (`uvicorn --workers 1` + `MAX_CONCURRENT_SCORING`) or upgrade to `PostgresSaver` before multi-worker scaling.
- **[Decision Needed — Policy v1.2] Documented Policy Ambiguities:** Retain and resolve the 4 minor ambiguities (`R-4.5` understatement asymmetry, `R-3.2` vs `R-10.3` fallback/escalation precedence, implicit `months_old < 0` in `R-4.2`, strict `>` vs `>=` `1,500,000` boundary in `R-8.3`) in a future `v1.2` release.

## 3. Safe Fixes Applied (F1–F4 Log)

| Fix | File(s) | Reason | Before | After |
|---|---|---|---|---|
| **F1** | `requirements.txt`, `requirements-api.txt`, `.env.example` | Missing pinned dependency manifests and env template for Phase 4 API serving | No `requirements*.txt` or `.env.example` existed in repo root | Added pinned 31-package `requirements.txt`, slim 21-package runtime `requirements-api.txt` (excluding `torch`, `mlflow`, `optuna`, `matplotlib`, `pyarrow`, `jupyter`), and secret-free 8-var `.env.example` |
| **F2** | `reports/claims_ledger_phase3.md`, `README.md`, `reports/results.md` | Phase 3 lacked an audited claims ledger, item `(h)` operational limitation (`SQLite` / free-tier quota), and reproduction block | Check #32 `WARN` (`8/9` limitations); no `claims_ledger_phase3.md` | Added `reports/claims_ledger_phase3.md`, appended `Phase 3 audit` log line, expanded `Known Limitations` (`9/9` items `(a)–(i)`), and added `How to Reproduce Phase 3` |
| **F3** | `tests/test_phase3_audit.py` | Add hermetic offline regression tests covering runtime decoupling (`F4`), dependency manifests, `.env.example`, and Phase 3 docs | No Phase 3 audit regression test module existed | Added 6 offline regression tests verifying `agent/inference.py` numeric parity, blocked heavy imports, `requirements-api.txt` pins, `.env.example`, and Phase 3 limitations/ledger |
| **F4** | `agent/inference.py` (new), `agent/nodes.py`, `agent/eval_agent.py` | Unmodified Checks #23–#24 **FAILED** because `agent/nodes.py` imported inference helpers from Phase 2 training/plotting modules (`src/explain.py`, `src/final_model.py`, `src/policy.py`, `src/xgb_cv.py`), pulling `matplotlib`, `torch`, `mlflow`, and `pyarrow` | Check #23 Peak RSS **`513.9 MB`** (`>512 MB` budget), import **`23.715s`**; Check #24 **`ImportError: matplotlib`** (`ERROR tests/test_agent.py`) | Moved pure-inference helpers into `agent/inference.py` (Phase 1–2 files untouched, `0.0` metric delta): Peak RSS **`291.0 MB`**, import **`6.478s`**, Check #24 **`PASS`** w/ heavy packages blocked |

## 4. Phase 4 Readiness Measurements (Checks #22–#26)

- **Thread Safety (Check #22):** `8/8` concurrent start+resume workflows succeeded on shared `SqliteSaver` (`errors=[]`). Safe for single-worker FastAPI prototype; switch to `PostgresSaver` or per-worker serialization before scaling workers.
- **Cold Start & Peak RSS (Check #23):** Post-`F4` API closure import `6.478s`, model load + compile `6.925s`, RSS after import `235.1MB`, Peak RSS **`291.0MB`** vs. 512 MB Render free tier (unmodified baseline was `23.715s` / `513.9MB` FAIL).
- **Runtime Dependency Closure (Check #24):** Blocking `torch`, `mlflow`, `optuna`, `matplotlib`, `pyarrow`, `jupyter`: `passed=True` (`requirements-api.txt` cleanly isolates serving dependencies from training libraries).
- **Neon Query Latency (Check #25):** First cold connection `2192.9ms`, new connection median **`2192.9ms`**, reused connection median **`100.2ms`** (`>20x` improvement via connection reuse/pooling).
- **Programmatic API Surface (Check #26):** Non-CLI entrypoints ready (`AgentRuntime`, `build_agent_graph`, `open_sqlite_checkpointer`, `validate_slip_path`); Day 19 adds `UPLOAD_DIR` allowlist + `.gitignore` update for `api_uploads/`.

## 5. What This Audit Cannot Prove

- Clean digital synthetic slips (`100` Day 13 + `25` Day 18 PDFs) do not measure real-world noisy OCR/scan extraction accuracy.
- Live Gemini availability, free-tier quota headroom under multi-user traffic, and uncached generation consistency are outside an offline gate audit.
- Risk scores across demo applicants reflect `~13` mapped features (`~190` missing Home Credit features stay `NaN`) and cannot validate real underwriting calibration.

## 6. Go / No-Go Decision for Phase 4

**GO FOR PHASE 4 (WITH DAY 19 DECISIONS NOTED).**
