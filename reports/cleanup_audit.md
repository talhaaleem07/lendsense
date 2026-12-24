# LendSense Public-Release Cleanup Audit

Read-only audit of the LendSense repository prior to public release. Full per-file and per-ignored-directory inventory is recorded in [cleanup_inventory.csv](cleanup_inventory.csv).

---

## 1. Inventory

- **Tracked files:** `517` files totaling `15,085,575` bytes (`14.39 MiB`).
- **Untracked non-ignored files:** `0` files (`0` bytes).
- **Local ignored items (metadata only; contents never read):** `14` items totaling `~5.65 GB`:
  - `data/` (`19` files, `2,807,119,651` B), `.venv/` (`65,174` files, `1,858,552,731` B), `web/node_modules/` (`34,622` files, `620,977,492` B), `web/.next/` (`2,481` files, `324,472,329` B), `models/` (`564` files, `33,653,048` B), `.git/` (`1,331` files, `15,379,316` B), `node_modules/` (`9` files, `132,440` B), `mlruns/` (`1,989` files, `53,890` B), `.pytest_cache/` (`20,859` B), `.ruff_cache/` (`4,622` B), `.env` (`1,709` B), `web/test-results/` (`45` B), `api_uploads/` (`0` B).

### Top-Level Directory Breakdown (Tracked)

| Directory | Files | Size (B) | Share | Last Mod | Purpose |
|---|---:|---:|---:|---|---|
| `reports/` | 146 | 8,993,683 | 59.62% | 2026-12-24 | Design docs, progress logs, frozen protocols/results, 73 PNGs |
| `notebooks/` | 1 | 1,883,543 | 12.49% | 2026-12-15 | `01_eda.ipynb` (embedded outputs) |
| `web/` | 113 | 1,167,699 | 7.74% | 2026-12-24 | Next.js 16 BFF + React UI + Vitest + Playwright E2E |
| `src/` | 28 | 1,003,639 | 6.65% | 2026-12-23 | Shared runtime helpers + offline ML training/eval/audit scripts |
| `demo/` | 129 | 603,407 | 4.00% | 2026-12-17 | 100 synthetic slips, 25 adversarial slips, JSON corpus |
| `api/` | 27 | 541,515 | 3.59% | 2026-12-23 | FastAPI backend, migrations (`001`–`006`), crypto, email, CLI |
| `tests/` | 28 | 435,837 | 2.89% | 2026-12-24 | Offline & DB pytest suites (API, security, ML, claims) |
| `agent/` | 11 | 199,636 | 1.32% | 2026-12-23 | LangGraph underwriting assistant, verification, memo, evals |
| `node_modules/` | 9 | 132,440 | 0.88% | 2026-12-23 | **Accidental tracked `.vitest-cache` at repo root** |
| `policy/` | 4 | 59,724 | 0.40% | 2026-12-17 | Frozen lending policy rules (`v1.0`, `v1.1`) |
| `(root)` | 13 | 33,072 | 0.22% | 2026-12-23 | `README.md`, `Dockerfile`, `render.yaml`, `requirements*.txt`, etc. |
| `scripts/` | 3 | 19,854 | 0.13% | 2026-12-24 | `ci_hygiene.py`, allowlist, `post_deploy_check.py` |
| `.github/` | 3 | 8,175 | 0.05% | 2026-12-24 | `ci.yml`, `dependabot.yml`, `PULL_REQUEST_TEMPLATE.md` |
| `artifacts/` | 2 | 3,351 | 0.02% | 2026-12-22 | `manifest.json`, `README.md` (weights/drift JSON ignored/external) |

### Extension Counts & Top Folders/Files

- **By extension (count / size):** `pdf` (132 / 373 KB), `py` (91 / 2.20 MB), `png` (73 / 7.47 MB), `md` (66 / 583 KB), `tsx` (54 / 436 KB), `ts` (36 / 328 KB), `json` (27 / 1.64 MB), `(none)` (12 / 136 KB), `sql` (6 / 12 KB), `yml` (4 / 10 KB), `ipynb` (1 / 1.88 MB).
- **Largest tracked files:** `notebooks/01_eda.ipynb` (`1,883,543` B), `reports/05_categorical_risk.png` (`378,889` B), `web/package-lock.json` (`352,524` B), `reports/ui/14_mobile_review.png` (`332,740` B), `reports/06_numeric_kde_by_target.png` (`320,621` B), `reports/09_multicollinearity_heatmap.png` (`270,953` B), `reports/08_ratio_features_deciles.png` (`225,499` B), `reports/openapi.json` (`203,999` B), `reports/52_calibration_by_group.png` (`187,986` B), `reports/04_univariate_distributions.png` (`186,643` B), `reports/07_top20_univariate_auc.png` (`185,760` B), `web/src/lib/api-types.generated.ts` (`176,448` B), `api/repository.py` (`168,764` B), `demo/ground_truth.json` (`149,686` B), `api/main.py` (`122,269` B).
- **Generated / temporary files:** `node_modules/.vitest-cache/*` (`9` tracked files, `132,440` B) should be `git rm --cached`; `116` untracked local `.pyc` / `__pycache__` / `.pytest_cache` / `.ruff_cache` / `web/.next` / `web/node_modules` items are ignored and safe for `LOCAL-CLEAN`.
- **Exact SHA-256 duplicates (`7` pairs):**
  - `6` slip PDFs duplicated between `demo/slips/slip_{006,011,015,024,036,040}.pdf` and `web/public/demo/slips/slip_{006,011,015,024,036,040}.pdf` (needed because Vercel deploys `web/` as root and serves `/demo/slips/*.pdf`).
  - `node_modules/.vite/vitest/CACHEDIR.TAG` and `node_modules/.vitest-cache/CACHEDIR.TAG` (both `DELETE`).

---

## 2. Classification & Recommended Actions

| Path / Glob | Files | Size (B) | Referenced By | Breakage if Removed | Action | Reason |
|---|---:|---:|---|---|---|---|
| `node_modules/` (root) | 9 | 132,440 | None | None | **DELETE** | Accidental tracked Vitest cache |
| `api/*`, `agent/*` | 38 | 741,151 | `Dockerfile`, CI, tests | App fails to run | **KEEP-CORE** | Production FastAPI + LangGraph runtime |
| `web/src/*`, `web/e2e/*`, `web/scripts/*`, `web/public/*` | 113 | 1,167,699 | Vercel root, CI | Web portal fails | **KEEP-CORE** | Next.js BFF + UI + Vitest/Playwright |
| `policy/*`, `artifacts/*` | 6 | 63,075 | `api/`, `agent/`, `src/`, `tests/` | Scoring/RAG breaks | **KEEP-CORE** | Frozen policy rules & model manifest |
| `demo/slips/*`, `demo/applications.json`, `demo/ground_truth.json` | 104 | 545,429 | `api/`, `tests/`, `web/` | Demo & tests break | **KEEP-CORE** | Synthetic demo slips & corpus |
| `demo/adversarial_slips/*` | 25 | 57,978 | `tests/test_adversarial.py` | Adversarial tests fail | **KEEP-EVIDENCE** | Backs adversarial QA metrics |
| `scripts/*`, `.github/*`, root configs (`Dockerfile`, `render.yaml`, `requirements*.txt`, `ruff.toml`) | 19 | 61,101 | Render, Vercel, CI | Deploy/CI breaks | **KEEP-CORE** | Build, deploy, hygiene, and CI configs |
| `README.md`, `LICENSE`, `SECURITY.md` | 3 | 19,428 | `tests/test_readme_claims.py` | Claims/governance fails | **KEEP-DOCS** | Public landing page & governance |
| `src/{extract,features,build_features,rag,policy_loader,drift,__init__}.py` | 7 | ~140 KB | `api/`, `agent/` | Runtime breaks | **KEEP-CORE** | Shared runtime modules |
| `src/{make_results_summary,audit_phase1,audit_phase2,audit_phase3}.py` | 4 | ~320 KB | `tests/test_phase3_audit.py`, `test_readme_claims.py` | Audit tests fail | **KEEP-EVIDENCE** | Reproduces summary JSON & audits |
| `src/` remaining ML training/eval scripts | 17 | ~540 KB | `tests/test_*`, `README.md` | Reproducibility commands break | **DECIDE** | Keep in `src/` or move to `ml/` |
| `tests/` (runtime/security/P1–P7 + ML/audit tests) | 28 | 435,837 | CI, `pytest` | Regression blind spots | **KEEP-CORE** / **KEEP-EVIDENCE** | Protects API, security, ML, claims |
| `notebooks/01_eda.ipynb` | 1 | 1,883,543 | None in runtime/CI | None | **DECIDE** | 12.5% of repo; strip outputs or archive |
| `reports/ui/*` | 18 | 1,142,146 | `README.md`, `test_readme_claims.py` | README images break | **KEEP-DOCS** | 15 README screenshots + index |
| `reports/ui_redesign/*` | 20 | 1,555,748 | `reports/ui_redesign_notes.md` | Working notes images break | **ARCHIVE** | P4–P6 working screenshots -> `docs/archive/ui_redesign/` |
| `reports/*{protocol,results,audit,claims_ledger}*` + ML PNG plots | 71 | ~4.51 MB | `make_results_summary.py`, `test_readme_claims.py`, `test_phase3_audit.py` | Evidence/claims tests fail | **KEEP-EVIDENCE** | Frozen protocols, results, ledgers, plots |
| `reports/day*_progress.md`, `prod_upgrade_progress.md`, `progress_log.md`, `day3_split_summary.md`, `api_smoke_day20.md`, `CHANGELOG.md` | 7 | 42,281 | `README.md`, `results_summary.json` (`day3_split_summary.md`) | `day3_split_summary.md` breaks `results_summary` | **MERGE** | Consolidate into `docs/PROJECT_JOURNAL.md` (keep `day3_split_summary.md` or update pointer) |
| `reports/{video_script,cv_bullets,interview_notes}.md` | 3 | 23,587 | None | None | **ARCHIVE** | Internal career/video notes; remove from public main |
| `reports/{production_upgrade_map,ui_redesign_brief,ui_redesign_notes,ui_components}.md` | 4 | 34,727 | `ui_design.md` | Minor doc links | **ARCHIVE** | Internal P0/P4–P6 notes -> `docs/archive/` |
| `reports/{architecture,api_design,db_schema,security_design,ui_design,deploy_runbook,monitoring_design,model_card,fairness_report,policy_summary,privacy_notes,e2e_report,pre_public_audit,production_upgrade_summary,...}.md` & `openapi.json` | 31 | 525,556 | `README.md`, `web/package.json` (`openapi.json`), `test_readme_claims.py` | Links & `npm run gen:api` break unless updated | **MOVE** | Core public docs -> `docs/` |

---

## 3. Coupling Map (Safe Relocation / Removal)

| Candidate | Referencing Files | Minimal Change Needed to Move/Remove Safely |
|---|---|---|
| `node_modules/.vitest-cache/*` (`DELETE`) | None | `git rm -r --cached node_modules` (already covered by `.gitignore`) |
| `reports/{video_script,cv_bullets,interview_notes}.md` (`ARCHIVE`) | None | Safe to remove or move out of public tree directly |
| `reports/day22_progress.md`, `day25_progress.md`, `prod_upgrade_progress.md`, `progress_log.md` (`MERGE`) | `README.md` (if linked) | Merge into `docs/PROJECT_JOURNAL.md`, update links, then delete/archive originals |
| `reports/day3_split_summary.md` (`KEEP-EVIDENCE` / `MERGE`) | `reports/results_summary.json`, `README.md` | **Do not delete** unless `src/make_results_summary.py` is updated (frozen claim source) |
| `reports/openapi.json` (`MOVE` -> `docs/openapi.json` or keep) | `web/package.json` (`gen:api`), `web/src/test/form-and-upload.test.tsx:174`, `api/export_openapi.py` | Update path in those 3 files if moved; simplest is keeping in `docs/openapi.json` or `api/` |
| `reports/ui_redesign/*` & working notes (`ARCHIVE`) | `reports/ui_redesign_notes.md`, `reports/ui_design.md` | Move together to `docs/archive/` and update 2 links in `ui_design.md` |
| `reports/*{protocol,results,audit,claims_ledger}*` | `src/make_results_summary.py`, `src/audit_phase*.py`, `tests/test_readme_claims.py`, `tests/test_phase3_audit.py` | **Impossible to remove without breaking evidence** — keep frozen |

---

## 4. Dead Code & Dependencies

- **Python AST import graph:** `0` unimported Python modules in `src/`, `api/`, `agent/`, or `scripts/` when `python -m` CLI entry points documented in `README.md`/CI/tests are included.
- **`requirements*.txt`:** All 23 packages in `requirements-api.txt` and 34 in `requirements.txt` are either imported directly or used as runtime/CLI plugins (`python-multipart`, `langgraph-checkpoint`, `langgraph-checkpoint-sqlite`, `psycopg-binary`, `ruff`, `pytest-cov`, `pip-audit`, `actionlint-py`, `jupyter`).
- **`web/package.json`:** `@radix-ui/react-tabs` is **unused** (`Tabs` in `web/src/components/ui/Interactive.tsx` uses custom ARIA tab buttons). Safe to uninstall in a later cleanup PR. (`react-dom` is used by Next.js/React runtime.)
- **`web/public/`:** `slip_{006,011,040}.pdf` are referenced dynamically via `web/public/demo/samples.json` (not unused).
- **`.env.example`:** `44` env vars defined; `0` unused.
- **Stale markers:** `0` `TODO`/`FIXME`/`XXX` comments across `.py`, `.ts`, `.tsx`, `.md`.

---

## 5. README & Docs Review

- **`README.md` current size:** `260` lines, `2,306` words (`17,989` B).
- **Heading outline:** `Live Demo` (10L), `Screenshots` (14L), `What It Does` (11L), `Architecture` (33L), `Key Results` (40L across 4 sub-tables), `How the ML Part Avoids Leakage` (10L), `How the GenAI Part Stays Safe` (11L), `Fairness and Limits` (6L), `Security and Operations` (10L), `Quality Gates` (7L), `Run It Locally` (47L), `Repository Map` (16L), `Limitations` (12L), `Data and Notices` (8L), `License and Contact` (3L).
- **Duplication & bloat:** `Architecture`, `How the ML Part Avoids Leakage`, `How the GenAI Part Stays Safe`, `Security and Operations`, and `Run It Locally` duplicate `reports/architecture.md`, `reports/results.md`, `reports/security_design.md`, and `reports/deploy_runbook.md`.
- **Broken relative links:** `1` found — `reports/prod_upgrade_progress.md:6` links to `file:///d:/lendsense/reports/production_upgrade_map.md` instead of relative `production_upgrade_map.md`.
- **Number consistency (`results_summary.json` vs `README.md`):** `tests/test_readme_claims.py` passes (`4/4`). One internal mismatch in `reports/results_summary.json:35`: `dataset_feature_count` has `"value": "148"` while `"safe_wording"` says `"205 leak-free features"`.
- **Target `README.md` (~170–180 lines):** Title & 2-sentence pitch -> Badges -> Hero screenshot (`14_mobile_review.png` / desktop review) -> Live Demo -> What It Does (5 bullets) -> Key Results (1 compact summary table) -> Architecture (1 Mermaid diagram) -> Tech Stack -> Quick Start (short 10-line local run) -> Documentation Index (links to `docs/` and `reports/`) -> Limitations (4 bullets) -> License & Contact. Move detailed ML/GenAI safety checklists and reproduction commands to `docs/architecture.md` and `docs/reproducibility.md`.

---

## 6. Progress & Journal Consolidation

- **9 day/progress artifacts found:** `reports/day3_split_summary.md`, `reports/api_smoke_day20.md`, `reports/day22_progress.md`, `reports/day25_progress.md`, `reports/prod_upgrade_progress.md`, `reports/progress_log.md`, `CHANGELOG.md`, plus Day sections inside `reports/results.md`.
- **Proposed `docs/PROJECT_JOURNAL.md` outline (5–10 lines per phase):**
  1. Phase 1: Data Split, Leak-Free Features & Baseline (`261,384` train / `46,127` test; `day3_split_summary.md`, `results.md`)
  2. Phase 2: Tuned XGBoost, Isotonic Calibration, Fairness & Policy Thresholds (`t_low=0.132`, `t_high=0.290`; `test_results.json`, `fairness_report.md`)
  3. Phase 3: Synthetic Slip Extraction, Policy RAG & LangGraph Agent (`extraction_results.json`, `rag_results.json`, `agent_test_results.md`)
  4. Phase 4: FastAPI + Postgres + Next.js Portal & Security Hardening (`api_smoke_day20.md`, `day22_progress.md`, `day25_progress.md`)
  5. Phase 5: Production Upgrade P1–P7 (Email Auth, Modes, AES-256-GCM, Onboarding, UI Overhaul; `prod_upgrade_progress.md`, `production_upgrade_summary.md`)
- **Safe to archive/delete after merge:** `day22_progress.md`, `day25_progress.md`, `api_smoke_day20.md`, `prod_upgrade_progress.md`, `progress_log.md`. Keep `day3_split_summary.md` as frozen evidence (referenced by `results_summary.json`).

---

## 7. Target Repository Structure (`<= 12` Top-Level Entries)

**Current (14 top-level entries):** `.github/`, `agent/`, `api/`, `artifacts/`, `demo/`, `node_modules/` *(junk)*, `notebooks/`, `policy/`, `reports/`, `scripts/`, `src/`, `tests/`, `web/`, plus 13 root files.

**Proposed (12 top-level directories + root config files):**
```text
.github/          # CI workflows & dependabot
agent/            # LangGraph underwriting assistant
api/              # FastAPI service, migrations, CLI
artifacts/        # Frozen manifest.json (weights external/ignored)
demo/             # Synthetic slips & demo corpus
docs/             # Public design docs, runbook, PROJECT_JOURNAL.md, archive/
notebooks/        # EDA notebook (outputs stripped) [or inside docs/archive/]
policy/           # Frozen lending policy rules
reports/          # Frozen evaluation JSONs/protocols/ledgers & plots
scripts/          # Hygiene & post-deploy check scripts
src/              # Shared runtime + ML reproducibility scripts
tests/            # Automated pytest suites
web/              # Vercel Next.js root
```
*(12 directories if `notebooks/` is moved to `docs/notebooks/` or `reports/` + `docs/` are kept cleanly separated; keeping `Dockerfile`, `render.yaml`, `README.md`, `LICENSE`, `SECURITY.md`, `requirements*.txt`, `ruff.toml`, `.env*.example` at root preserves Vercel, Render, and Docker deployments.)*

- **Files requiring edits after `MOVE`:** `README.md` (doc links), `web/package.json` & `web/src/test/form-and-upload.test.tsx` & `api/export_openapi.py` (if `openapi.json` moves), `tests/test_readme_claims.py` (relative link checks).

---

## 8. Public Readiness by Directory & Top 20 Cleanup Wins

| Directory | Recruiter Value | Risk | Size |
|---|---|---|---|
| `README.md` + `web/` | **HIGH** | Low (CSP, no secrets) | 1.19 MB |
| `api/` + `agent/` | **HIGH** | Low (hygiene-checked) | 741 KB |
| `src/` + `tests/` | **HIGH** | Low | 1.44 MB |
| `policy/` + `demo/` + `artifacts/` | **MEDIUM** | Low (fictional data only) | 666 KB |
| `reports/` | **MEDIUM** | Medium (clutter/internal notes) | 8.99 MB |
| `notebooks/` | **LOW** | Low (1.88 MB output bloat) | 1.88 MB |
| `node_modules/` (root) | **LOW** | **HIGH** (accidental cache commit) | 132 KB |

**Top 20 Cleanup Wins:** (1) Untrack root `node_modules/.vitest-cache`, (2) Condense `README.md` from 260 to ~180 lines, (3) Archive/remove `video_script.md`, `cv_bullets.md`, `interview_notes.md`, (4) Consolidate 7 progress/day logs into `docs/PROJECT_JOURNAL.md`, (5) Strip outputs from `notebooks/01_eda.ipynb` (`~1.8 MB` saved), (6) Move public architecture/design/runbook docs from `reports/` to `docs/`, (7) Archive `reports/ui_redesign/` & P0/P4–P6 working notes to `docs/archive/`, (8) Fix broken `file://` link in `prod_upgrade_progress.md`, (9) Uninstall unused `@radix-ui/react-tabs`, (10) Fix `148` vs `205` label in `results_summary.json`, (11–15) Group ML plots in `reports/plots/`, (16–20) Run `LOCAL-CLEAN` on `.next/`, `.pytest_cache/`, `.ruff_cache/`, `web/test-results/`, `__pycache__/`.

---

## 9. Git History Note

- **History:** `49` commits on `main`; `.git/` size is `15,379,316` B (`14.67 MiB`).
- **Keep history vs fresh squash:** Keeping the 49-commit history preserves engineering provenance, Render/Vercel Git integrations, and CI commit links, while `node_modules/.vitest-cache` (`132 KB`) and `01_eda.ipynb` (`1.88 MB`) remain in past blobs. Squashing to 1 commit shrinks `.git/` slightly (~2 MB) but breaks existing deploy webhooks, commit SHAs, and day-by-day engineering evidence. **Recommendation:** Keep history; simply `git rm --cached` the root `node_modules/` and clean the working tree via normal commits.

---

## 10. Decisions You Must Make (`DECIDE`)

1. **`notebooks/01_eda.ipynb` (`1.88 MB`):** *Recommendation:* Strip cell outputs (`nbstripout` / Jupyter Clear All Outputs) and move to `docs/notebooks/01_eda.ipynb` so the code stays readable without 1.88 MB of inline PNGs.
2. **ML training scripts in `src/` (`17` files):** *Recommendation:* Keep in `src/` for now (moving to `ml/` requires updating `README.md` and `tests/test_*.py` imports for minimal gain).
3. **`reports/ui_redesign/` (`20` PNGs, `1.56 MB`):** *Recommendation:* Move to `docs/archive/ui_redesign/` (or keep 2–3 hero shots in `reports/ui/` during P8) so `reports/` only holds canonical evaluation evidence.
4. **Git history (`49` commits, `15.4 MB`):** *Recommendation:* Preserve git history; do not force-push or squash.
