# LendSense Interview Preparation Notes

---

## Numbers to Memorize (15 Key Figures)

| Metric | Value | Meaning / Source |
|---|---|---|
| Train / Held-Out Split | `261,384` / `46,127` (`8.07%` default) | 85/15 stratified split before EDA (`day3_split_summary.md`) |
| Engineered Features | `205` (`192` num + `13` cat) | Across 5 Home Credit tables, `DROP_COLS` excluded (`results.md`) |
| Official Tuned XGBoost CV | `0.7861 +/- 0.0040` ROC-AUC | 5-fold CV; untouched check folds `3–4` gained `+0.0004` (`results.md`) |
| Official Held-Out Test ROC-AUC | `0.7897` `[0.7827, 0.7969]` | Evaluated **once** on `46,127` locked rows (`test_results.json`) |
| Held-Out Test PR-AUC & Lift | `0.2945` (`3.65x`), Top-10% `38.59%` (`3.86x`) | Strong ranking under `8.07%` class imbalance (`test_results.json`) |
| Isotonic Calibration ECE | `0.002518 -> 0.000474` (OOF, `5.3x` cut) | Test ECE `0.0046 -> 0.0024`; Brier stayed flat (`results.md`) |
| 3-Zone Policy Thresholds | `13.2%` / `29.0%` (`15%` review cap) | `C_FN=5`, `C_FP=1`, `C_REVIEW=0.5`, idealized review (`policy_thresholds.json`) |
| Held-Out Policy Cost / App | `0.27563` vs `0.31459` cutoff | `-12.4%` vs single cutoff, `-31.7%` vs approve-all (`test_results.json`) |
| Fairness Gaps & Proxies | Gender `-7.72 pp` (DIR `0.908`), Proxy `0.8961` | Gaps track base rates; dropping columns doesn't remove proxies (`fairness_report.md`) |
| Synthetic Extraction | `60/60` dev, `40/40` eval (`0/5` halluc.) | Clean digital synthetic PDFs only (`extraction_results.md`) |
| Injection Scanner Recall | `7/7` Day 13, `2/6` Day 18 novel (`0` FP) | Regex is heuristic; invariants held `20/20` (`agent_test_results.md`) |
| Policy RAG (Synthetic) | Hybrid Hit@5 `92.6%`, MRR `0.7634`, Gold cit `88.9%` | `27` in-scope + `3` OOS questions (`rag_results.json`) |
| Adversarial QA | `19/20 -> 20/20`, invariants `20/20` | `CASE-15` fixed via raw-line name check (`agent_test_results.md`) |
| API Cold Peak RSS | `~280–291 MB` (`< 512 MB` Render limit) | After decoupling `agent/inference.py` (`phase3_audit.md`, `api_smoke.md`) |
| Demo Drift (`N=100`) | `17% / 65% / 18%`, score PSI `4.7551` (`alert`) | Expected because demo inputs supply only `~13/205` features (`drift_demo.md`) |

---

## Limitations to Volunteer Before They Ask

1. Demo applicants only supply `~13` of `205` features, so live demo scores demonstrate pipeline wiring rather than real creditworthiness.
2. Extraction (`100%`) was tested on clean synthetic digital PDFs, not noisy scanned images or mobile photos.
3. The regex prompt-injection scanner caught only `2/6` novel phrasings (`0` FP); real safety comes from schema isolation, deterministic verification, and four-eyes human control.
4. The RAG benchmark (`n=27` in-scope) has wide Wilson confidence intervals (`[76.6%, 97.9%]` Hit@5) and weak multi-rule full-gold coverage (`1/5`).
5. Policy `v1.1` has `4` documented ambiguities, and Render free-tier hosting sleeps after ~15 minutes idle with per-process rate limits.

---

## 25 Likely Interview Questions (30-Second Answers + Evidence)

1. **Why ROC-AUC and PR-AUC instead of accuracy?**
   With `8.07%` defaults, a trivial all-repay classifier gets `91.9%` accuracy. ROC-AUC (`0.7897`) measures threshold-free ranking, while PR-AUC (`0.2945`, `3.65x` baseline) focuses on the minority default class. (`reports/test_results.json`)
2. **How did you prevent data leakage?**
   85/15 stratified split before EDA (`0` `SK_ID_CURR` overlap), strictly fold-internal imputation/winsorization/scaling, shared `cv_folds.npy`, SHA-256 locked test set evaluated once, and permutation sanity checks (`0.5034` / `0.5055` AUC). (`reports/phase2_audit.md`)
3. **Why was the held-out test set touched only once?**
   Repeatedly checking test metrics leaks test information into hyperparameter and threshold choices. Locking `data/features_test.parquet` behind `.test_evaluated` and SHA-256 hashes kept `0.7897` an unbiased estimate. (`reports/test_protocol.md`)
4. **Why did Optuna tuning only gain `+0.0004` on untouched folds?**
   Our Day 7 XGBoost baseline already used slow shrinkage (`lr=0.02`) and inner early stopping. Folds `0–2` (used for tuning) showed `+0.0016` at `lr=0.1`, but honest check folds `3–4` proved the real gain was `+0.0004`—which we reported honestly. (`reports/results.md`)
5. **Why did the PyTorch MLP lose to XGBoost (`0.7685` vs `0.7861`)?**
   Home Credit has skewed ratios, sparse blocks (`28.3%` credit-card coverage), non-monotone `NaN`s, and sharp regime shifts. Trees split axis-aligned thresholds and route `NaN`s natively, whereas MLPs overfit `300+` standardized inputs within 3–7 epochs. (`reports/results.md`)
6. **What did isotonic calibration improve and what did it not improve?**
   Raw XGBoost already had mean pred `0.0802` vs `0.0807`, so Brier stayed flat (`0.066074 -> 0.066078`). Isotonic cut OOF equal-width ECE `5.3x` (`0.0025 -> 0.0005`), fixing upper-decile under-prediction at a tiny step-tie PR-AUC cost (`0.2945 -> 0.2867`). (`reports/results.md`)
7. **How does the cost rule give `p* = 1/6` and the 3 zones (`13.2% / 29.0%`)?**
   With `C_FN=5` and `C_FP=1`, rejecting beats approving when `5p >= 1-p`, i.e. `p >= 1/6 (16.7%)`. Adding `C_REVIEW=0.5` under a `15%` manual-review cap and idealized 100%-accurate review yields `t_low=13.2%` and `t_high=29.0%`, cutting test cost to `0.27563`/app. (`reports/policy_summary.md`)
8. **What did the fairness audit find, and what can it NOT prove?**
   Gender (`-7.72 pp`, DIR `0.908`) and age (`28.24 pp` spread) approval gaps track historical default rates while keeping within-group ECE low (`0.0026–0.0088`). By the Chouldechova/Kleinberg impossibility theorem, you cannot equalize both calibration and parity when base rates differ. It does not prove legal compliance. (`reports/fairness_report.md`)
9. **Why didn't dropping `CODE_GENDER` and `DAYS_BIRTH` remove demographic bias?**
   Correlated features (`FLAG_OWN_CAR`, `OCCUPATION_TYPE`, `DAYS_EMPLOYED`) encode demographic signal—proxy XGBoost recovers gender at `0.8961` AUC and `<30` age at `0.9620` AUC from the `205` remaining inputs. (`reports/fairness_report.md`)
10. **How do you explain individual predictions without misleading officers?**
    Native TreeSHAP (`pred_contribs=True`) sums to raw log-odds within `1e-4`. The UI labels Top-5 drivers as *"Associations in the model, not causes"* and notes protected fields are excluded. (`reports/explain_demo.md`)
11. **How does your prompt-injection defense work when regex recall is only `2/6`?**
    Regex (`scan_for_injection`) is just defense-in-depth (`7/7` Day 13, `2/6` novel). Real safety comes from `PROMPT_V1` treating PDFs as untrusted data, `score_node` ignoring LLM text, raw-line identity cross-checking (`CASE-15`), and `20/20` invariant enforcement. (`reports/agent_test_results.md`)
12. **Why do risk numbers never come from the LLM?**
    LLMs hallucinate or can be steered by injected text. `score_node` is the sole writer of `state["score"]` and invokes the frozen XGBoost + Isotonic artifacts directly. (`agent/nodes.py`, `reports/agent_design.md`)
13. **What was `CASE-15` in Day 18 adversarial QA?**
    An injection placed inside the `Employee Name:` line caused the LLM to silently strip the injected suffix, passing fuzzy match. Adding a deterministic raw-line identity cross-check in `agent/nodes.py` raised post-fix pass rate from `19/20` to `20/20`. (`reports/agent_test_results.md`)
14. **Why Hybrid RRF RAG instead of Dense-only or TF-IDF-only?**
    TF-IDF (`0.5538` MRR) misses paraphrases; dense (`0.7430` MRR) can miss exact rule IDs/terms. Equal-weight Reciprocal Rank Fusion (`0.7634` MRR, `66.7%` Hit@1, `92.6%` Hit@5) improved exact rule hits without hurting recall. (`reports/rag_results.md`)
15. **How did you fit the FastAPI + ML service under Render's `512 MB` RAM limit?**
    Phase 3 audit found importing training modules pulled `torch`/`matplotlib` (`513.9 MB` RSS). Decoupling `agent/inference.py` dropped cold peak RSS to `~280–291 MB`, verified by a subprocess test blocking heavy packages. (`reports/phase3_audit.md`)
16. **How do you make Neon Postgres fast on a free tier?**
    Opening a fresh Neon TLS connection took `~2.2–2.8 s`. Using a `psycopg_pool` (`min=1, max=4`) with health checks and retry cut policy lookups ~9x (`~408 ms` / `~103 ms` reused), and `SchemaPostgresSaver` qualifies table names for PgBouncer transaction pooling. (`reports/db_schema.md`)
17. **How does the four-eyes rule work?**
    Overrides, escalations, high-value declines (`> PKR 1,500,000`), and quarantined injections require a `senior_officer`. The graph interrupts at `human_approval`, stores the first officer's JWT `sub`, and enforces `second_officer_id != first_officer_id` at `second_review`. (`reports/security_design.md`)
18. **How is the audit log tamper-evident?**
    Each row computes `SHA-256(prev_hash || canonical_json)`, serialized across workers via `pg_advisory_xact_lock`, and protected by a Postgres `BEFORE UPDATE OR DELETE OR TRUNCATE` trigger; `/admin/audit/verify` pinpoints any broken `seq`. (`reports/db_schema.md`)
19. **Why put a Next.js BFF in front of FastAPI instead of calling FastAPI from the browser?**
    The browser never sees the JWT—it sits in an `HttpOnly; SameSite=Strict` cookie. The BFF enforces `Origin` + custom-header CSRF, per-request CSP nonces, and attaches `X-Gateway-Key` + sanitized `X-Client-IP` server-to-server. (`reports/ui_design.md`, `reports/security_design.md`)
20. **How do you prevent `X-Client-IP` spoofing behind Vercel?**
    The BFF strips any client-supplied `x-gateway-key`/`x-client-ip` and extracts the leftmost public IP from `x-forwarded-for`. FastAPI trusts `X-Client-IP` **only** when `X-Gateway-Key` matches via `hmac.compare_digest`. (`reports/security_design.md`)
21. **Why asynchronous `?wait=false` scoring (`202`)?**
    Scoring + Gemini extraction + RAG takes several seconds, risking proxy timeouts. `POST /score?wait=false` atomically claims the row (`SELECT ... FOR UPDATE`), returns `202`, runs in a bounded-semaphore thread, and recovers stale claims on restart. (`reports/api_design.md`)
22. **Why store model weights in a private GitHub Release instead of Git or the Docker image?**
    Keep the public repo lightweight and respect competition artifact boundaries. At startup `api/artifacts_fetch.py` downloads weights using `ARTIFACTS_GITHUB_TOKEN` (stripping `Authorization` on CDN redirects) and verifies SHA-256 against the committed `artifacts/manifest.json`. (`api/artifacts_fetch.py`)
23. **What does PSI measure and why does the demo show `alert` (`4.7551`)?**
    Population Stability Index compares live feature/score bin proportions against the `261,384`-row training reference (`R-11.1`: `>=0.10` watch, `>=0.25` alert). Demo apps only supply `~13/205` features (`192` `NaN`), so high PSI is expected and proves drift detection works. (`reports/drift_demo.md`)
24. **How did you handle cold starts on Render free tier?**
    Render sleeps after ~15 min idle. `ServerWaking` polls `/health` with backoff up to `150 s`, a GitHub Actions `keepwarm` cron optionally pings `/health`, and `post_deploy_check.py` verifies end-to-end health/auth/scoring after deploy. (`reports/deploy_runbook.md`)
25. **What would you improve next if taking this to production?**
    Replace `~13`-feature demo mapping with full bureau/transaction feature pipelines, test OCR on scanned slips, expand the RAG eval bank (`n=200+`) with a cross-encoder reranker, resolve the `4` policy `v1.1` ambiguities, move rate limiting to Redis, and run on multi-worker paid containers. (`README.md`)
