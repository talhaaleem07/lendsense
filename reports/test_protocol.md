# LendSense — Day 11 Locked Held-Out Test Protocol

**Frozen Timestamp:** `2026-12-16T20:59:07`  
**One-Time Evaluation Rule:** `data/features_test.parquet` (`46,127` rows) may be evaluated **EXACTLY ONCE** via `python -m src.final_eval --evaluate-once`. No hyperparameter, feature, calibrator, threshold, or model choice may be altered after evaluation begins. Any crash occurring after the test file has been read still creates `models/.test_evaluated` and is logged.

## 1. Frozen Official Pipeline
- **Official Model:** Tuned XGBoost trained on `100%` of `data/features_train.parquet` (`n = 261,384`, `n_features = 205`, `DROP_COLS` excluded, fixed category vocabularies from `models/categories.json` with unseen levels mapped to `NaN`).
- **Fixed Hyperparameters:** `n_estimators = 1677` (`round(mean best_iteration=1676.2) + 1`, no early stopping), `learning_rate = 0.02`, `max_depth = 5`, `min_child_weight = 52.5399`, `subsample = 0.9099`, `colsample_bytree = 0.3658`, `reg_lambda = 0.1393`, `scale_pos_weight = 1`, `SEED = 42`.
- **Frozen Calibrator:** `models/calibrator_isotonic.joblib` (Isotonic Regression fit strictly on `261,384` train OOF predictions).
- **Frozen 3-Zone Policy (`models/policy_thresholds.json`):** `approve` if `p_cal < 0.131983`, `review` if `0.131983 <= p_cal < 0.290179`, `reject` if `p_cal >= 0.290179` (`C_FN = 5.0`, `C_FP = 1.0`, `C_REVIEW = 0.5`, `review_capacity = 15%`, perfect-review idealization).
- **Secondary Comparison Models (Not Selected):** Full-train `LogisticRegression + all tables` (`C=0.1`) and full-train `PyTorch MLP` (`6` fixed epochs from median `best_epoch`) scored solely for Test column comparison.

## 2. Frozen Artifact SHA-256 Checksums
| Artifact Key | Path | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `xgb_final` | `models/xgb_final.json` | 4,674,798 | `5aaad70a71c1e04d0a6dbf7af2792aee491edcdebd90b5f8c228c0edeffd4632` |
| `final_model_meta` | `models/final_model_meta.json` | 12,434 | `b0ec5b35e8127f1533c885e0ec9d90cabd1cffe1754e1ff5e6fec5252d7f51c8` |
| `calibrator_isotonic` | `models/calibrator_isotonic.joblib` | 3,447 | `71c2809bd15e6acac80702a4b7bdb19a5d548506d602aa80c8bcf46b09a56592` |
| `policy_thresholds` | `models/policy_thresholds.json` | 1,081 | `2a79c3895e242b45baaaf61171ab5c4a5028e2330f491d9e5c41e9465bc7408f` |
| `categories` | `models/categories.json` | 2,975 | `6c334d70c32e5a37234aeaf6b2d91ee12fc5e01ee90d35f4a9c6dbc0dba58ebd` |
| `logreg_final` | `models/logreg_final.joblib` | 15,270 | `b11db5d09a3d976532e7e5bdd4c4b443787f31c2c686e63381dbaaab1f58ed56` |
| `mlp_final` | `models/mlp_final.pt` | 1,435,216 | `f77f00c18fcb54d2f4d349eaf9c65d9eee02d4292b981dc9f64d9c435a79d25c` |
| `mlp_final_preprocessor` | `models/mlp_final_preprocessor.joblib` | 11,386 | `49bc80d35405f43d4e7b5fba61bbd8626d60da067a9587157db0ece870b87281` |

## 3. Metrics & Uncertainty Pre-Registered for Reporting
- **Official Model (Raw & Calibrated):** ROC-AUC, PR-AUC (with PR-AUC random baseline = test default rate), Brier score, log-loss, ECE (10 equal-width and 10 equal-frequency bins), max decile error, mean predicted vs. actual default rate, 10-decile calibration table, top-10% and top-20% defaulter capture rates & lift.
- **Policy Evaluation (Frozen Thresholds):** Zone shares & default rates (`approve`, `review`, `reject`), expected cost per applicant vs. baselines (`approve everyone`, `reject everyone`, single theoretical cutoff `p* = 1/6`), precision/recall/F1 at `p* = 1/6` and at `t_high`, plus accuracy alongside the trivial always-approve baseline warning (`~0.919`).
- **Bootstrap Uncertainty & CV Comparison:** `1,000`-resample stratified bootstrap (`SEED = 42`) 95% intervals for test ROC-AUC, PR-AUC, Brier score, and cost per applicant; comparison against 5-fold CV (`0.7861 +/- 0.0040`, train OOF 95% bootstrap CI `[0.7829, 0.7890]`).

## 4. Red-Flag Criteria (Investigate by Reading Only — Never Retune)
1. **Leakage Flag:** Held-out test `ROC-AUC > 0.82`.
2. **Generalization / Drift Flag:** Held-out test `ROC-AUC < 0.76` (normal expectation is within `+/- 0.01` of `0.786`).
3. **Calibration Breakdown Flag:** Test calibrated ECE or max decile error materially worse than CV (`ECE_ew > 0.005` or `> 3x` CV ECE `0.000474`, or `max decile error > 2.0 pp`).
4. **Zone Ordering Inversion:** Actual zone default rates fail `approve < review < reject`.
