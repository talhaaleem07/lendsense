# LendSense — Model Benchmark Results

All models are evaluated using identical 5-fold stratified cross-validation (`models/cv_folds.npy`, `SEED = 42`) on `data/train.parquet` (`n = 261,384`, `DROP_COLS` excluded for fairness).

| Model | CV ROC-AUC (mean +/- std) | PR-AUC | Test ROC-AUC |
| --- | --- | --- | --- |
| Logistic Regression | `0.7454 +/- 0.0036` | `0.2246 +/- 0.0073` (OOF: `0.2241`) | locked until Day 11 |
| Logistic Regression + bureau | `0.7503 +/- 0.0031` | `0.2312 +/- 0.0079` (OOF: `0.2307`) | locked until Day 11 |
| Logistic Regression + all tables | `0.7693 +/- 0.0034` | `0.2532 +/- 0.0071` (OOF: `0.2528`) | locked until Day 11 |
| XGBoost | `0.7856 +/- 0.0040` | `0.2772 +/- 0.0083` (OOF: `0.2768`) | locked until Day 11 |
| XGBoost (tuned) | `0.7861 +/- 0.0040` | `0.2775 +/- 0.0089` (OOF: `0.2771`) | locked until Day 11 |
| PyTorch MLP | `0.7685 +/- 0.0046` | `0.2560 +/- 0.0095` (OOF: `0.2532`) | locked until Day 11 |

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

### Day 7 Findings (5-Fold CV XGBoost on Full Feature Table)
- **CV Delta vs. Day 6 Logistic Regression (`models/cv_folds.npy`, paired folds):** ROC-AUC **`+0.0163`** (`0.7693 -> 0.7856`, `+0.0151` to `+0.0180` across all 5 folds) and PR-AUC **`+0.0240`** (`0.2532 -> 0.2772`, `3.43x` over random baseline `0.0807`; overall OOF ROC-AUC `0.7856`, PR-AUC `0.2768`, mean OOF prediction `0.0802` vs. train default rate `0.0807`).
- **Early Stopping & Tree Count (`best_iteration`):** Clean inner stratified 90/10 splits (`random_state=42`, outer validation folds untouched) gave per-fold `best_iteration = [1247, 1270, 1360, 1383, 1696]`, **mean `1391.2`** (median `1360.0`), `205` raw features (`192` numeric `float32` + `13` categorical saved in `models/categories.json`).
- **Top 5 Most Important Features (5-Fold Average Gain Share, `reports/xgb_feature_importance.png`, no feature `> 30%` — max `4.17%` avg gain / `14.98%` total gain):**
  1. `EXT_SOURCE_2`: **`4.17%`** avg gain share (`14.03%` total gain share)
  2. `EXT_SOURCE_3`: **`4.08%`** avg gain share (`14.98%` total gain share)
  3. `CC_UTILIZATION_MEAN_12M`: **`1.60%`** avg gain share (`1.28%` total gain share)
  4. `EXT_SOURCE_1`: **`1.50%`** avg gain share (`4.99%` total gain share)
  5. `NAME_CONTRACT_TYPE`: **`1.37%`** avg gain share (`0.30%` total gain share)

### Day 8 Findings (Resumable Optuna XGBoost Tuning & Honest Re-Fit)
- **Study & Best Parameters (`models/optuna_day8.db`, `40` trials: `30` complete, `10` pruned, `0` failed; `TPESampler(seed=42)`, `MedianPruner(n_startup_trials=8)`):** Best **Trial #29** used `max_depth=5`, `min_child_weight=52.54`, `subsample=0.9099`, `colsample_bytree=0.3658`, `reg_lambda=0.1393` (top 3 parameter importances: `colsample_bytree` `39.5%`, `max_depth` `18.5%`, `subsample` `17.6%`).
- **Fast-Protocol Gain (`lr=0.1`, outer validation folds `0–2` only):** **`+0.0016`** (`0.7825 -> 0.7841` vs. enqueued Day 7 baseline Trial #0).
- **Final Re-Fit (`lr=0.02`, `n_estimators=3000`, `early_stopping_rounds=100`, `models/oof_xgb_tuned.npy`):** CV ROC-AUC **`0.7861 +/- 0.0040`**, CV PR-AUC **`0.2775 +/- 0.0089`** (OOF ROC-AUC `0.7861`, PR-AUC `0.2771`, `3.44x` over random `0.0807`; mean OOF prediction `0.0802` vs. default rate `0.0807`); `best_iteration = [1775, 1751, 1500, 1794, 1561]` (**mean `1676.2`**, median `1751.0`; zero folds `< 100` or capped at `3000`).
- **Paired Deltas vs. Day 7 (`models/xgb_summary.json`):**
  - **Folds `0–2` (optimistic — used for tuning):** ROC-AUC **`+0.0005`** (`0.7856 -> 0.7861`), PR-AUC **`+0.0007`** (`0.2792 -> 0.2798`).
  - **Folds `3–4` (honest — untouched check folds):** ROC-AUC **`+0.0004`** (`0.7857 -> 0.7861`), PR-AUC **`-0.0004`** (`0.2743 -> 0.2739`).
  - **All 5 folds overall:** ROC-AUC **`+0.0005`** (`0.7856 -> 0.7861`, positive on `5/5` folds: `[+0.0003, +0.0004, +0.0009, +0.0008, +0.0000]`), PR-AUC **`+0.0002`** (`0.2772 -> 0.2775`).
- **Honest Conclusion:** Trust folds `3–4` (`+0.0004` ROC-AUC, `-0.0004` PR-AUC) over the fast-protocol gain (`+0.0016`). Tighter column subsampling (`0.366`) and higher `min_child_weight` (`52.5`) gave a real but small `+0.0004` ROC-AUC edge on unseen folds (at ~20% more trees and flat PR-AUC), while slow `lr=0.02` shrinkage already closed most of the `lr=0.1` gap seen on Day 7 defaults.

### Day 9 Findings (5-Fold CV PyTorch Tabular MLP & Honest Comparison)
- **Honest Verdict:** **MLP did not beat XGBoost.** Trained with strict fold-inside numeric preprocessing (`winsorize [0.1%, 99.9%] -> log1p/signed-log for |skew|>5 -> missing indicators -> median -> StandardScaler -> clip[-10, 10]`, `304–305` numeric dims + `13` entity embeddings, `BCEWithLogitsLoss`, `pos_weight=None`), the `512->256->128->1` MLP reached **CV ROC-AUC `0.7685 +/- 0.0046`** and **CV PR-AUC `0.2560 +/- 0.0095`** (overall OOF ROC-AUC `0.7680`, PR-AUC `0.2532`, mean OOF prediction `0.0875` vs. default rate `0.0807`).
- **Paired Comparisons (Identical `models/cv_folds.npy`):**
  - **vs. XGBoost (tuned):** ROC-AUC **`-0.0176`** (`0.7861 -> 0.7685`), PR-AUC **`-0.0215`** (`0.2775 -> 0.2560`); MLP lost all 5 folds (`-0.0144` to `-0.0207`).
  - **vs. XGBoost (Day 7):** ROC-AUC **`-0.0172`** (`0.7856 -> 0.7685`), PR-AUC **`-0.0213`** (`0.2772 -> 0.2560`).
  - **vs. Logistic Regression + all tables:** ROC-AUC **`-0.0008`** (`0.7693 -> 0.7685`), PR-AUC **`+0.0027`** (`0.2532 -> 0.2560`).
- **Epochs & Alternative Check:** Early stopping on the inner 10% split peaked fast (`best_epoch = [6, 6, 3, 7, 3]`, **mean `5.0`**, median `6.0`). A 2-fold exploratory variant on folds `0–1` (`256->128->64`, dropouts `0.4/0.4/0.3`, `lr=5e-4`, `weight_decay=1e-3`) nudged mean inner-ES AUC from `0.7738` to `0.7758` (`+0.0020`, outer folds `0–1` `0.7670 -> 0.7691`), confirming the main architecture remains the official Day 9 result and capacity reduction does not close the ~1.7 pp gap to XGBoost.
- **Informational Fixed Blends (NOT Official Model):** `0.5 * XGB_tuned + 0.5 * MLP` scored OOF ROC-AUC **`0.7820`** / PR-AUC **`0.2740`**, and `0.7 * XGB_tuned + 0.3 * MLP` scored **`0.7851`** / **`0.2770`** — both slightly below `XGB_tuned` alone (`0.7861` / `0.2771`).
- **Why Tree Models Win on Tabular Credit Data:** Home Credit features combine mixed-scale skewed ratios, sparse block coverage (`HAS_CC` at `28.3%`), non-monotone missingness signals, sharp contract-term regime shifts (`TERM`), and `50+` collinear pairs. Gradient-boosted trees partition axis-aligned thresholds and route `NaN` values natively per split, whereas an MLP fits smooth global linear-nonlinear combinations across `300+` standardized inputs and missingness flags, causing rapid overfitting within 3–7 epochs without matching tree split precision.

### Day 10: Calibration and Policy (Isotonic Calibration + 3-Zone Underwriting)
- **Honest Cross-Validated Calibration (5-Fold OOF of Tuned XGBoost, `n = 261,384`, train default rate `0.080728`):**

| Method | Brier Score | Log-Loss | ECE (Equal-Width) | ECE (Equal-Freq) | Max Decile Error | ROC-AUC | PR-AUC | Mean Pred |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw XGB (`models/oof_xgb_tuned.npy`) | 0.066074 | 0.237604 | 0.002518 | 0.003404 | 1.081 pp | 0.786058 | 0.277076 | 0.080213 |
| **Isotonic (CV, Selected)** | **0.066078** | **0.237845** | **0.000474** | **0.000834** | **0.149 pp** | 0.785383 | 0.274011 | 0.080735 |
| Platt Scaling (CV, Logit) | 0.066081 | 0.237615 | 0.002541 | 0.003442 | 0.969 pp | 0.786020 | 0.276976 | 0.080729 |

- **Calibrator Selection & Honest Assessment:** Selected **Isotonic Regression** (`models/calibrator_isotonic.joblib`, 90 unique probability steps on full OOF fit; verified finite, in `[0, 1]`, and monotone non-decreasing across a 1,001-point grid). Raw tuned XGBoost was already near-calibrated (`0.080213` vs. `0.080728`), so neither calibrator improved Brier score (`+0.000004` isotonic, `+0.000007` Platt) or log-loss (`+0.000241` / `+0.000011`). However, isotonic cut equal-width ECE by ~5.3x (`0.002518 -> 0.000474`), equal-frequency ECE by ~4.1x (`0.003404 -> 0.000834`), and max decile error by ~7.3x (`1.081 pp -> 0.149 pp`), repairing the S-curve under-prediction in deciles 8–9 where linear-in-logit Platt cannot bend. The trade-off is a minor ranking dip (`-0.000675` ROC-AUC, `-0.003065` PR-AUC) caused by discrete step ties.
- **Known Limitation for Day 11:** The calibrator is fitted on 5-fold OOF predictions (`~80% * 90%` training rows per fold), whereas Day 11's final model will be trained on 100% of training rows (`~1,676` trees), so its raw score scale can shift slightly; the true check is the one-time Day 11 held-out test evaluation with this calibrator and thresholds frozen.

- **Decile Calibration Table (Raw vs. Isotonic CV):**

| Decile | n | Raw Pred | Actual (Raw Sort) | Raw Diff | Isotonic CV Pred | Actual (Iso Sort) | Iso Diff |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26,139 | 0.96% | 0.92% | -0.05 pp | 0.89% | 1.03% | +0.14 pp |
| 2 | 26,138 | 1.74% | 1.43% | -0.31 pp | 1.42% | 1.33% | -0.09 pp |
| 3 | 26,138 | 2.45% | 2.29% | -0.16 pp | 2.32% | 2.31% | -0.01 pp |
| 4 | 26,139 | 3.25% | 3.05% | -0.19 pp | 3.02% | 3.00% | -0.02 pp |
| 5 | 26,138 | 4.22% | 4.05% | -0.17 pp | 4.01% | 4.12% | +0.12 pp |
| 6 | 26,138 | 5.47% | 5.32% | -0.15 pp | 5.35% | 5.28% | -0.06 pp |
| 7 | 26,139 | 7.22% | 7.57% | +0.35 pp | 7.60% | 7.65% | +0.05 pp |
| 8 | 26,138 | 9.92% | 10.45% | +0.53 pp | 10.44% | 10.34% | -0.10 pp |
| 9 | 26,138 | 14.78% | 15.86% | +1.08 pp | 15.79% | 15.89% | +0.10 pp |
| 10 | 26,139 | 30.21% | 29.78% | -0.42 pp | 29.90% | 29.76% | -0.15 pp |

- **Plain-Language Meaning of Calibrated Risk:** When the calibrated model assigns an applicant `20%` risk (`0.20`), it means that out of a representative group of `100` applicants scored at `20%`, roughly `20` will default and `80` will repay — verified empirically within `0.15 pp` per decile above. Unlike uncalibrated ranking scores, a true probability lets underwriting teams weigh expected default loss (`5 * p`) directly against rejection opportunity cost (`1 * (1 - p)`) and review expense (`0.5`).

- **Cost-Based 3-Zone Policy & Thresholds (`models/policy_thresholds.json`):**
  - **Documented Assumptions:** Default loss `C_FN = 5.0` units, false-reject opportunity loss `C_FP = 1.0` unit, manual review fee `C_REVIEW = 0.5` units, manual queue cap `15%`, and the **perfect-review idealization** (human underwriters resolve reviewed loans with 100% accuracy; realistic `< 100%` human accuracy would increase effective review cost and slightly narrow the review zone). Without a queue cap, reviewing beats approving once `5p >= 0.5` (`p >= 0.10`) and beats rejecting until `1 - p <= 0.5` (`p < 0.50`). Under the `15%` queue cap (`401`-quantile grid search), the optimal band compresses around the densest borderline segment to **`t_low = 0.131983`** (`low` < `0.1320`) and **`t_high = 0.290179`** (`medium` `[0.1320, 0.2902)`, `high` >= `0.2902`).

| Zone | Threshold Rule | Applicants | Share | Actual Default Rate | Zone Cost |
| --- | --- | ---: | ---: | ---: | ---: |
| Approve | `p < 0.1320` | 211,536 | 80.93% | 4.49% | 47,495.0 |
| Manual Review | `0.1320 <= p < 0.2902` | 39,183 | 14.99% | 19.16% | 19,591.5 |
| Reject | `p >= 0.2902` | 10,665 | 4.08% | 38.39% | 6,571.0 |
| **Total (Final OOF)** | — | **261,384** | **100.00%** | **8.07%** | **73,657.5 (`0.281798`/app)** |

- **Defaulter Capture & Confusion Matrix:** `review + reject` captures **`54.98%`** of all defaults (`11,602` of `21,101`). Treating human review as resolved without error yields effective `TN = 233,712` (`202,037` auto-approve + `31,675` review), `FP = 6,571`, `FN = 9,499`, `TP = 11,602` (`4,094` auto-reject + `7,508` review).
- **Baselines & Honest Cross-Validated Cost:**
  - Approve everyone: `0.403640` / applicant; Reject everyone: `0.919272` / applicant.
  - Single theoretical cutoff (`p* = C_FP / (C_FP + C_FN) = 1/6 = 0.166667`, `13.17%` rejected): `0.320972` / applicant.
  - Single empirical cutoff (`capacity = 0%`, `t = 0.167336`, `13.10%` rejected): `0.321118` / applicant (`CV = 0.322216`).
  - **3-Zone Policy (5-Fold Honest CV):** Pooled out-of-fold cost **`0.283288`** / applicant (fold mean `0.283288 +/- 0.006458`, range `[0.276795, 0.290415]`), beating every baseline (`-12.1%` vs. CV no-review cutoff). Note that fold-to-fold isotonic plateau shifts caused held-out review shares on folds `0` (`16.49%`) and `2` (`15.77%`) to slightly exceed the `15%` training-fold target (mean across 5 folds: `14.66%`).
- **Sensitivity Summary (`reports/policy_sensitivity.csv`, plots `reports/30_*.png`–`33_*.png`):**
  - `C_FN/C_FP = 3:1`: Cost drops from `0.2184` (no review) to `0.2014` (`CV 0.2014`, 10% cap) and saturates at `0.2006` (`CV 0.2012`) under 15% and 20% caps because the unconstrained review queue only fills `12.32%` (`[0.1673, 0.4832)`).
  - `C_FN/C_FP = 5:1`: Cost drops from `0.3211` (no review) to `0.2922` (`CV 0.2916`, 10% cap), `0.2818` (`CV 0.2833`, 15% cap), and `0.2745` (`CV 0.2747`, 20% cap).
  - `C_FN/C_FP = 10:1`: Cost drops from `0.4906` (no review) to `0.4511` (`CV 0.4521`, 10% cap), `0.4323` (`CV 0.4313`, 15% cap), and `0.4159` (`CV 0.4159`, 20% cap), capturing `~71.0%–71.1%` of all defaulters.
