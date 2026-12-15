# LendSense — Model Benchmark Results

All models are evaluated using identical 5-fold stratified cross-validation (`models/cv_folds.npy`, `SEED = 42`) on `data/train.parquet` (`n = 261,384`, `DROP_COLS` excluded for fairness).

| Model | CV ROC-AUC (mean +/- std) | PR-AUC | Test ROC-AUC |
| --- | --- | --- | --- |
| Logistic Regression | `0.7454 +/- 0.0036` | `0.2246 +/- 0.0073` (OOF: `0.2241`) | locked until Day 11 |
| XGBoost | TBD | TBD | TBD |
| PyTorch MLP | TBD | TBD | TBD |

- **PR-AUC random baseline (= train default rate):** `0.0807` (`8.0728%`) — Logistic Regression lifts PR-AUC by `2.78x` (`0.2246` vs. `0.0807`).
- **Chosen Logistic Regression regularization `C`:** `0.1` (`solver="lbfgs"`, `class_weight=None`, `119` raw features -> `284–285` encoded columns per fold; selected strictly by highest mean 5-fold CV ROC-AUC over `C in {0.01, 0.1, 1.0}`).
