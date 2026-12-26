# LendSense Model & System Card

> **Portfolio Demonstration Disclaimer:** LendSense is a historical portfolio prototype built on the public Home Credit Default Risk dataset (`n = 307,511`) and fictional lending policy `v1.1`. It is **not** validated for real-world credit underwriting and must never be used to approve, price, or decline actual loans. Final decisions always remain with a human officer.

---

## 1. Model Details & Deployed Artifacts

- **Official Model:** Optuna-tuned XGBoost (`xgboost_tuned_final`, `1,677` trees, `lr = 0.02`, `max_depth = 5`, `min_child_weight = 52.54`, `subsample = 0.9099`, `colsample_bytree = 0.3658`, `reg_lambda = 0.1393`, `seed = 42`), trained on `2026-12-16T20:53:32`.
- **Calibrator:** Cross-validated Isotonic Regression (`calibrator_isotonic.joblib`, 90 steps, `out_of_bounds="clip"`).
- **Policy Version:** Fictional Underwriting Policy `v1.1` (`56` rules, `11` sections, thresholds `13.2%` / `29.0%`).
- **Deployed Artifact Manifest (`artifacts/manifest.json`, SHA-256 verified at startup):**

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `xgb_final.json` | `4,674,798` | `5aaad70a71c1e04d0a6dbf7af2792aee491edcdebd90b5f8c228c0edeffd4632` |
| `final_model_meta.json` | `12,434` | `b0ec5b35e8127f1533c885e0ec9d90cabd1cffe1754e1ff5e6fec5252d7f51c8` |
| `calibrator_isotonic.joblib` | `3,447` | `71c2809bd15e6acac80702a4b7bdb19a5d548506d602aa80c8bcf46b09a56592` |
| `policy_thresholds.json` | `1,081` | `2a79c3895e242b45baaaf61171ab5c4a5028e2330f491d9e5c41e9465bc7408f` |
| `categories.json` | `2,975` | `6c334d70c32e5a37234aeaf6b2d91ee12fc5e01ee90d35f4a9c6dbc0dba58ebd` |
| `drift_reference.json` (optional) | `9,761` | `31ed4efdc8231c6b914bddd9767cc7d8a480b3e0b338c003d93d3969fe8e26d2` |

*(Weights are not committed to the public repository; in production they are fetched from a private GitHub Release and verified against `artifacts/manifest.json`.)*

---

## 2. Intended Use & Out-of-Scope Use

- **Intended Use:** End-to-end technical portfolio demonstration of leak-free tabular credit scoring, isotonic probability calibration, cost-based triage, TreeSHAP explanations, bounded GenAI document extraction/policy RAG, human-in-the-loop LangGraph checkpointing, and RBAC/audit controls.
- **Out-of-Scope Use:** Real consumer lending, live credit bureau integration, automated adverse-action notices, or any production decisioning without regulatory validation, domain recalibration, and legal review.

---

## 3. Data, Splits & Feature Exclusions

- **Dataset:** Kaggle Home Credit Default Risk (`307,511` applications across `5` tables: `application_{train,test}`, `bureau` + `bureau_balance`, `previous_application`, `installments_payments`, `POS_CASH_balance`, `credit_card_balance`). Not included in this repository.
- **Split:** Stratified 85/15 split before EDA (`seed = 42`): `261,384` training rows (`8.0728%` default) and `46,127` locked hold-out test rows (`8.0734%` default).
- **Features & Exclusions:** `205` engineered features (`192` numeric `float32` + `13` categorical). Direct sensitive/ID/target attributes (`DROP_COLS`: `CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `NAME_EDUCATION_TYPE`, `CNT_CHILDREN`, `SK_ID_CURR`, `TARGET`) were excluded before training.

---

## 4. Training, Evaluation & Calibration

- **5-Fold Stratified CV (`n = 261,384`, identical `cv_folds.npy`):**
  - Logistic Regression + all tables: ROC-AUC `0.7693 +/- 0.0034`, PR-AUC `0.2532 +/- 0.0071`
  - XGBoost (Day 7 baseline): ROC-AUC `0.7856 +/- 0.0040`, PR-AUC `0.2772 +/- 0.0083`
  - **XGBoost (Optuna-tuned, official):** ROC-AUC `0.7861 +/- 0.0040`, PR-AUC `0.2775 +/- 0.0089` (`+0.0004` honest ROC-AUC gain on untouched check folds `3–4`)
  - PyTorch Tabular MLP: ROC-AUC `0.7685 +/- 0.0046`, PR-AUC `0.2560 +/- 0.0095`
- **One-Time Locked Held-Out Test (`n = 46,127`, 1,000 bootstrap resamples):**
  - **Raw ROC-AUC:** `0.7897` (`95% CI [0.7827, 0.7969]`; calibrated `0.7895` `[0.7824, 0.7966]`)
  - **Raw PR-AUC:** `0.2945` (`95% CI [0.2815, 0.3083]`, `3.65x` over `0.0807` baseline; calibrated `0.2867` `[0.2742, 0.3002]`)
  - **Top-10% Risk Capture:** `38.59%` of defaulters (`3.86x` lift)
  - Secondary test checks: Logistic Regression `0.7731`, PyTorch MLP `0.7698`
- **Calibration:** Isotonic regression reduced equal-width ECE `5.3x` on OOF (`0.002518 -> 0.000474`) and `1.9x` on test (`0.0046 -> 0.0024`), while Brier score stayed flat (`0.066074 -> 0.066078` OOF; `0.06535 -> 0.06535` test) and step ties slightly lowered calibrated PR-AUC (`0.2945 -> 0.2867`).

---

## 5. Cost-Based Decision Policy & Explainability

- **Cost Model (`policy_thresholds.json`):** Default loss `C_FN = 5.0`, false-reject loss `C_FP = 1.0`, manual review cost `C_REVIEW = 0.5`, review queue cap `15%`, **assuming 100% accurate human review** (an explicit idealization).
- **Zones:** `Approve` (`p < 13.2%`), `Manual Review` (`13.2% <= p < 29.0%`), `Reject` (`p >= 29.0%`).
- **Held-Out Test Cost (`n = 46,127`):** `0.27563`/applicant `[0.26973, 0.28167]` (zones `81.15% / 14.97% / 3.89%`) vs. `0.31459` single theoretical cutoff (`p* = 1/6`) and `0.40367` approve-all.
- **Explainability:** Native XGBoost TreeSHAP (`pred_contribs=True`) decomposes each prediction into exact log-odds contributions (`<= 1e-4` additivity error) surfaced as Top-5 drivers with the explicit caveat that SHAP reflects **model associations, not causal effects**.

---

## 6. Fairness, Proxies & Monitoring

- **Subgroup Audit (OOF `n = 261,384`):** Observed auto-approval gaps track historical default-rate differences (`M` vs. `F`: `-7.72 pp`, DIR `0.908`, default rates `10.13%` vs. `7.00%`; age `<30` vs. `30-39`: `-12.09 pp`, DIR `0.843`, age spread `28.24 pp`) while within-group ECE remains low (`0.0026–0.0088`).
- **Proxy Leakage:** Dropping sensitive columns did not remove demographic signal—3-fold proxy XGBoost predicts excluded gender at `0.8961` ROC-AUC and age `<30` at `0.9620` ROC-AUC from the remaining `205` inputs.
- **Drift Monitoring:** `GET /admin/drift` tracks Population Stability Index (PSI) against `261,384` training rows (`R-11.1`: `warn >= 0.10`, `alert >= 0.25`, `min_samples = 20`). Because demo applicants supply only `~13/205` features, demo traffic triggers `alert` (`score PSI = 4.7551` on `N = 100` demo apps) as expected.

---

## 7. Known Limitations & Human Oversight

1. **Partial demo feature vector (`~13/205`):** Remaining `192` features are `NaN`, so live demo scores demonstrate pipeline wiring rather than real borrower risk.
2. **Synthetic GenAI evaluations:** Extraction (`60/60` dev, `40/40` eval) and RAG (`92.6%` Hit@5, `88.9%` gold citations on `27` in-scope questions) were measured on clean synthetic digital PDFs and a small question bank; regex injection recall on novel Day 18 phrasings was `2/6` (`0/20` FP), requiring code invariants (`I1–I8`: `20/20`).
3. **Human-in-the-loop control:** The LLM never computes or alters risk scores, cannot issue approvals, and must pass through PostgreSQL-checkpointed `human_approval` (with RBAC and four-eyes enforcement for overrides, escalations, and high-value declines) plus a SHA-256 hash-chained `audit_log`.
