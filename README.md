# LendSense

An AI-assisted loan underwriting prototype that verifies applicant documents, predicts calibrated default risk, checks lending policies via RAG, and drafts decision memos for human loan officers.

## Progress Log
- **Day 1:** Initialized repository structure, environment, and Home Credit dataset.
- **Day 2:** Completed leak-free EDA (`notebooks/01_eda.ipynb`, `reports/eda_findings.md`, 9 plots) on the 85% train split (261,384 rows) — verified 8.07% default rate (PR-AUC baseline 0.0807), 17.94% `DAYS_EMPLOYED = 365243` sentinel (100% `ORGANIZATION_TYPE == 'XNA'`), bidirectional missingness signals, `TERM` contract-regime jump, and age/gender proxy correlations.
- **Day 3:** Implemented stateless cleaning and deterministic 85/15 stratified split (`src/data.py`, `tests/test_data.py`, `reports/day3_split_summary.md`).
- **Day 4:** Added stateless ratio features (`src/features.py`) and 5-fold CV Logistic Regression baseline (`src/baseline.py`, `C=0.1`, mean CV ROC-AUC `0.7454 +/- 0.0036`, PR-AUC `0.2246 +/- 0.0073`, MLflow + `models/cv_folds.npy`, `models/oof_logreg.npy`).
- **Day 5:** Built chunked credit-bureau & `bureau_balance` features (`src/features.py`, `data/bureau_features.parquet`, `29` `BU_*` cols, `85.66%` train coverage); Logistic Regression + bureau (`C=0.1`) improved CV ROC-AUC `+0.0049` (`0.7503 +/- 0.0031`) and PR-AUC `+0.0066` (`0.2312 +/- 0.0079`).
- **Day 6:** Built chunked PA/INS/POS/CC aggregations (`src/features.py`, `src/build_features.py`, `57` new features -> `212` total cols in `data/features_train.parquet` & `data/features_test.parquet`); Logistic Regression + all tables (`C=0.1`) reached CV ROC-AUC `0.7693 +/- 0.0034` (`+0.0191` vs. Day 5) and PR-AUC `0.2532 +/- 0.0071` (`+0.0220`).
- **Phase 1 Audit:** Ran 24-check gate audit (`src/audit_phase1.py`, `reports/phase1_audit.md`, 4 OOF plots `20_..23_`) — **GO for Phase 2** (`19 PASS`, `5 WARN`, `0 FAIL`; permutation ROC-AUC `0.5034`, Day 6 OOF ROC-AUC `0.7693`, PR-AUC `0.2528`, Brier `0.06727`, ECE `0.00245`, `17/17` pytest passing; flagged `.gitignore` UTF-8 BOM on `data/`).