# LendSense — Model Benchmark Results

All models are evaluated using identical 5-fold stratified cross-validation (`models/cv_folds.npy`, `SEED = 42`) on `data/train.parquet` (`n = 261,384`, `DROP_COLS` excluded for fairness).

| Model | CV ROC-AUC (mean +/- std) | PR-AUC | Test ROC-AUC |
| --- | --- | --- | --- |
| Logistic Regression | `0.7454 +/- 0.0036` | `0.2246 +/- 0.0073` (OOF: `0.2241`) | locked until Day 11 |
| Logistic Regression + bureau | `0.7503 +/- 0.0031` | `0.2312 +/- 0.0079` (OOF: `0.2307`) | locked until Day 11 |
| Logistic Regression + all tables | `0.7693 +/- 0.0034` | `0.2532 +/- 0.0071` (OOF: `0.2528`) | locked until Day 11 |
| XGBoost | TBD | TBD | TBD |
| PyTorch MLP | TBD | TBD | TBD |

- **PR-AUC random baseline (= train default rate):** `0.0807` (`8.0728%`) — Logistic Regression lifts PR-AUC by `2.78x` (`0.2246` vs. `0.0807`), adding credit-bureau features reaches `2.86x` (`0.2312`), and adding all four Home Credit history tables reaches **`3.14x`** (`0.2532`).
- **Chosen Logistic Regression regularization `C`:** `0.1` (`solver="lbfgs"`, `class_weight=None`, `119` raw features -> `284–285` encoded columns per fold; selected strictly by highest mean 5-fold CV ROC-AUC over `C in {0.01, 0.1, 1.0}`).

### Day 5 Findings (Credit Bureau & Bureau Balance Features)
- **CV Delta vs. Day 4 (`C = 0.1`, identical `models/cv_folds.npy`):** ROC-AUC **`+0.0049`** (`0.7454 -> 0.7503`, std `0.0036 -> 0.0031`) and PR-AUC **`+0.0066`** (`0.2246 -> 0.2312`), with gains on every fold (`148` raw features -> `332–333` encoded columns; train bureau coverage `85.66%`).
- **Top 5 new `BU_*` features by oriented univariate ROC-AUC (non-null rows, all `<= 0.75`):**
  1. `BU_DEBT_TO_CREDIT`: **`0.5944`** (`82.9%` coverage, higher -> higher risk)
  2. `BU_ACTIVE_RATIO`: **`0.5837`** (`85.7%` coverage, higher -> higher risk)
  3. `BU_DAYS_CREDIT_RECENT`: **`0.5809`** (`85.7%` coverage, more recent inquiry -> higher risk)
  4. `BU_DAYS_CREDIT_OLDEST`: **`0.5766`** (`85.7%` coverage, shorter history -> higher risk)
  5. `BU_DAYS_UPDATE_RECENT`: **`0.5573`** (`85.7%` coverage, more recent update -> higher risk)

### Day 6 Findings (Previous Apps, Installments, POS Cash & Credit Card Tables)
- **CV Delta vs. Day 5 (`C = 0.1`, identical `models/cv_folds.npy`):** ROC-AUC **`+0.0191`** (`0.7503 -> 0.7693`, `+0.0239` vs. Day 4) and PR-AUC **`+0.0220`** (`0.2312 -> 0.2532`, `+0.0286` vs. Day 4), lifting all 5 folds (`205` raw features -> `429–430` encoded columns). Train coverage: `PA` `94.64%`, `INS` `94.83%`, `POS` `94.11%`, `CC` `28.28%`.
- **Top new Day 6 features by oriented univariate ROC-AUC (non-null rows, all `<= 0.75`):**
  1. `CC_UTILIZATION_MEAN_12M`: **`0.6383`** (`23.1%` coverage, higher -> higher risk)
  2. `CC_UTILIZATION_MEAN`: **`0.6291`** (`28.0%` coverage, higher -> higher risk)
  3. `CC_DRAWINGS_ATM_MEAN`: **`0.6084`** (`19.9%` coverage, higher -> higher risk)
  4. `CC_UTILIZATION_MAX`: **`0.6084`** (`28.0%` coverage, higher -> higher risk)
  5. `CC_BALANCE_MEAN`: **`0.6051`** (`28.3%` coverage, higher -> higher risk)
  6. `INS_DPD_MEAN_365D`: **`0.5770`** (`70.6%` coverage, higher -> higher risk)
  7. `INS_LATE_SHARE_365D`: **`0.5741`** (`70.6%` coverage, higher -> higher risk)
  8. `PA_CREDIT_TO_APP_MEAN`: **`0.5729`** (`94.3%` coverage, higher -> higher risk)
