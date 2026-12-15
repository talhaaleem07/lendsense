# LendSense

An AI-assisted loan underwriting prototype that verifies applicant documents, predicts calibrated default risk, checks lending policies via RAG, and drafts decision memos for human loan officers.

## Progress Log
- **Day 1:** Initialized repository structure, environment, and Home Credit dataset.
- **Day 2:** Completed leak-free EDA (`notebooks/01_eda.ipynb`, `reports/eda_findings.md`, 9 plots) on the 85% train split (261,384 rows) — verified 8.07% default rate (PR-AUC baseline 0.0807), 17.94% `DAYS_EMPLOYED = 365243` sentinel (100% `ORGANIZATION_TYPE == 'XNA'`), bidirectional missingness signals, `TERM` contract-regime jump, and age/gender proxy correlations.
- **Day 3:** Implemented stateless cleaning and deterministic 85/15 stratified split (`src/data.py`, `tests/test_data.py`, `reports/day3_split_summary.md`).

