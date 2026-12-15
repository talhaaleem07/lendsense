# LendSense — Phase 1 Gate Audit (Days 1–6)

**Gate Status:** **GO for Phase 2** (`19 PASS`, `5 WARN`, `0 FAIL`)  
**Audit Scope:** Training partition (`data/features_train.parquet`, `n = 261,384 x 212`) and code/pipeline artifacts only. `data/test.parquet` and `data/features_test.parquet` remained **locked** (only Parquet schema/metadata inspected via `pyarrow.parquet`).  
**Runtime / Peak RSS:** `144.2s` / `2004.5 MB`

## 1. Phase 1 Audit Checklist

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | features_train vs train.parquet alignment & key uniqueness | **PASS** | rows=261,384 vs 261,384; SK_ID_CURR identical=True; TARGET identical=True; dup_SK_ID_CURR=0 |
| 2 | Row preservation, inf/NaN/constant/duplicate cols, dtype sanity | **PASS** | rows=261,384; inf_cols=0; all_nan=0; constant=0; duplicate_col_pairs=0; unexpected_str_cols=0 (16 expected categoricals) |
| 3 | Column-name collisions and silent merge suffixes | **PASS** | total_cols=212; _x/_y_suffixes=0; dup_names=False; block_counts={'base': 123, 'ratios': 3, 'BU': 29, 'PA': 18, 'INS': 15, 'POS': 12, 'CC': 12} |
| 4 | Train vs held-out Parquet metadata/schema parity (no data loaded) | **PASS** | names_identical=True; arrow_dtypes_identical=True; cols=212; test_rows_metadata=46,127 |
| 5 | CV fold balance and OOF prediction arrays integrity | **PASS** | fold_sizes=[52277, 52277, 52277, 52277, 52276]; max_fold_rate_diff=0.0015 pp (limit 0.2 pp); all_3_OOF_valid=True |
| 6 | Static scan: zero TARGET/cross-applicant stats inside feature builders | **PASS** | builder_TARGET_hits=[]; cross_row_fill_hits=[]; DROP_COLS_count=7 |
| 10 | DAYS_* sign conventions and 365243 sentinel absence | **WARN** | sentinel_365243_hits=0; past_only_DAYS_gt_0=0; other_DAYS_gt_0={'BU_DAYS_UPDATE_RECENT': (15, 372.0)} |
| 11 | Missingness by block (>50%) and HAS_* vs NaN pattern parity | **PASS** | cols>50%_miss=[base:41/121; ratios:0/3; BU:4/29; PA:0/18; INS:0/15; POS:0/12; CC:10/12]; HAS_*_mismatches=0 |
| 12 | Outliers (max vs p99.9) and extreme skewness (|skew| > 50) | **WARN** | 8 monetary/ratio cols with /skew/ > 50 (out of 38 checked): AMT_INCOME_TOTAL (skew=380.5, max=1.17e+08, p99.9=9e+05), BU_MAX_OVERDUE_AMT (skew=249.6, max=1.16e+08, p99.9=6.11e+05), BU_DEBT_TO_CREDIT (skew=-228.4, max=6.99, p99.9=1.31), CC_PAY_MIN_RATIO_MEAN (skew=221.3, max=4.71e+05, p99.9=955), INS_PAYMENT_RATIO_MEAN (skew=171.7, max=8.48e+03, p99.9=23), BU_TOTAL_OVERDUE_AMT (skew=145.5, max=3.76e+06, p99.9=2.09e+04), BU_CREDIT_SUM_TOTAL (skew=79.6, max=1.02e+09, p99.9=3.25e+07), BU_CREDIT_SUM_MEAN (skew=71.4, max=1.98e+08, p99.9=8.72e+06) |
| 7 | Univariate ROC-AUC (>0.75 screen) & |corr with TARGET| > 0.3 | **PASS** | evaluated=192 numeric features; max_AUC=0.6803 (EXT_SOURCE_3); features>0.75=0; /corr/>0.3=0 |
| 13 | Highly collinear numeric feature pairs (|r| > 0.95) | **WARN** | 50 pairs with /r/ > 0.95; top pairs: FLAG_EMP_PHONE vs DAYS_EMPLOYED_ANOM (r=-0.9999); OBS_30_CNT_SOCIAL_CIRCLE vs OBS_60_CNT_SOCIAL_CIRCLE (r=0.9985); YEARS_BUILD_AVG vs YEARS_BUILD_MEDI (r=0.9984); FLOORSMIN_AVG vs FLOORSMIN_MEDI (r=0.9973); FLOORSMAX_AVG vs FLOORSMAX_MEDI (r=0.9970) |
| 8 | Permutation sanity test (shuffled TARGET, Fold 0 Day 6 LR) | **PASS** | permuted_ROC_AUC=0.5034 (expected ~0.50, pass band [0.49, 0.51], fail >0.52) |
| 9 | Pipeline-in-CV audit (imputer/scaler/OHE fit per training fold) | **PASS** | build_preprocessor lines (72, 98) called inside evaluate_cv lines (162, 257) fold loop only=True; external_fits=[] |
| 14 | OOF discrimination & probability scoring (ROC-AUC, PR-AUC, Brier, log-loss) | **PASS** | ROC-AUC=0.7693; PR-AUC=0.2528 (vs random 0.0807, 3.13x); Brier=0.06727; LogLoss=0.24321 |
| 15 | Trivial accuracy vs F1-threshold accuracy (imbalance check) | **WARN** | trivial_all_zero_acc=0.9193 vs maxF1_model_acc=0.8591 — accuracy is misleading at 8.07% default prevalence; rely on ROC-AUC/PR-AUC |
| 16 | F1-optimal (optimistic OOF ref) & Top-5/10/20% precision/recall/F1 | **PASS** | maxF1(optimistic)=0.3204 at t=0.1614 (P=0.2623, R=0.4115, CM=[TN=215,864, FP=24,419, FN=12,418, TP=8,683]); Top10%: P=0.2815, R=0.3487, F1=0.3115 |
| 17 | Cumulative defaulter capture & lift in Top 10% and Top 20% | **PASS** | Top10%_capture=34.87% (lift=3.49x); Top20%_capture=53.88% (lift=2.69x) |
| 18 | OOF calibration across 10 predicted risk deciles | **PASS** | mean_pred=8.0744% vs actual=8.0728%; ECE=0.00245; max_decile_abs_diff=0.56 pp |
| 19 | Cross-fold ROC-AUC & PR-AUC stability (<= 3 LOO-std) | **PASS** | ROC_spread=0.0084 (std=0.0034, max_LOO_z=2.04); PR_spread=0.0154 (std=0.0071, max_LOO_z=1.47) |
| 20 | Day 4 -> Day 5 -> Day 6 ablation progression (saved JSONs only) | **PASS** | ROC: 0.7454 -> 0.7503 -> 0.7693; PR: 0.2246 -> 0.2312 -> 0.2532 |
| 21 | Full test suite execution (pytest tests/) | **PASS** | exit_code=0; 17 passed in 15.21s |
| 22 | Deterministic temp rebuild of ratios & bureau table (shape & col checksum) | **PASS** | ratios_ok=True; bureau_rebuilt_shape=(305811, 29) vs saved=(305811, 29); col_sha256=aaee073b8003fbb7 (match=True) |
| 23 | Privacy scan of notebooks/ and reports/ for raw rows or SK_ID_* | **PASS** | scanned_files=4; df_head_sample_hits=0; sk_id_assign_hits=0; unexplained_bare_id_hits=0 |
| 24 | .gitignore coverage for sensitive/large directories | **WARN** | missing_patterns=['data/']; covered=['\ufeffdata/', 'models/', '.env', '.venv/', '__pycache__/', '.pytest_cache/', 'mlruns/']; tracked_artifact_dirs_MB={reports: 2.2, notebooks: 1.8, src: 0.36} |

## 2. Prediction Quality (Honest 5-Fold OOF, Day 6 `LogisticRegression`, `C=0.1`)

- **Discrimination & Probability Scoring:** OOF ROC-AUC = **`0.7693`**, OOF PR-AUC = **`0.2528`** (**`3.13x`** over random baseline `0.0807`), Brier score = **`0.06727`**, log-loss = **`0.24321`**.
- **Accuracy Caveat:** Trivial all-non-default accuracy is **`0.9193`** (`91.93%`) vs. **`0.8591`** at the F1-optimal threshold—accuracy is uninformative at `8.07%` default prevalence.
- **F1-Optimal Threshold (Optimistic In-Sample-OOF Reference — Day 10 sets cost-based threshold):** Threshold `t = 0.1614` yields F1 = **`0.3204`** (Precision = **`0.2623`**, Recall = **`0.4115`**); Confusion matrix: `TN = 215,864`, `FP = 24,419`, `FN = 12,418`, `TP = 8,683`.
- **Queue-Capacity Operating Points (Flagging Top Riskiest Applicants):**

| Flagged Share | Threshold | Precision | Recall (Capture Rate) | F1 | Lift |
| --- | --- | --- | --- | --- | --- |
| Top 5% (`13,069`) | `0.2546` | `0.3441` | `21.31%` | `0.2632` | `4.26x` |
| Top 10% (`26,138`) | `0.1841` | `0.2815` | `34.87%` | `0.3115` | `3.49x` |
| Top 20% (`52,277`) | `0.1203` | `0.2175` | `53.88%` | `0.3099` | `2.69x` |

- **Plain-Language Reading:** Ranking applicants by predicted risk captures **`34.87%`** of all defaulters in the riskiest 10% (`3.49x` lift) and **`53.88%`** in the riskiest 20% (`2.69x` lift). Because `class_weight=None` preserves training priors, uncalibrated OOF probabilities already align closely with observed default rates (`mean pred = 8.0744%` vs. `actual = 8.0728%`, `ECE = 0.00245`, max decile error `0.56 pp`).

### OOF Calibration by Predicted Risk Decile

| Decile | Count | Mean Pred Prob | Actual Default Rate | Diff (Actual - Pred, pp) |
| --- | --- | --- | --- | --- |
| 1 | 26,139 | `0.9880%` | `1.1248%` | `+0.14` |
| 2 | 26,138 | `1.8408%` | `1.9053%` | `+0.06` |
| 3 | 26,138 | `2.6270%` | `2.4983%` | `-0.13` |
| 4 | 26,139 | `3.4984%` | `3.4202%` | `-0.08` |
| 5 | 26,138 | `4.5394%` | `4.1587%` | `-0.38` |
| 6 | 26,138 | `5.8528%` | `5.8000%` | `-0.05` |
| 7 | 26,139 | `7.6387%` | `7.6055%` | `-0.03` |
| 8 | 26,138 | `10.2574%` | `10.7162%` | `+0.46` |
| 9 | 26,138 | `14.7955%` | `15.3531%` | `+0.56` |
| 10 | 26,139 | `28.7056%` | `28.1457%` | `-0.56` |

### Phase 1 Ablation Progression (Identical `models/cv_folds.npy`)

| Milestone | Raw Features | Encoded Cols | CV ROC-AUC (mean +/- std) | CV PR-AUC (mean +/- std) |
| --- | --- | --- | --- | --- |
| Day 4: Base + Ratios | 119 | 285 | `0.7454 +/- 0.0036` | `0.2246 +/- 0.0073` |
| Day 5: + Bureau | 148 | 333 | `0.7503 +/- 0.0031` | `0.2312 +/- 0.0079` |
| Day 6: + All Tables | 205 | 430 | `0.7693 +/- 0.0034` | `0.2532 +/- 0.0071` |

### Top 10 Features by Univariate ROC-AUC & Diagnostic Lists

| Rank | Feature | Oriented AUC | Coverage | Pearson r | Spearman r |
| --- | --- | --- | --- | --- | --- |
| 1 | `EXT_SOURCE_3` | `0.6803` | `80.1%` | `-0.1795` | `-0.1672` |
| 2 | `EXT_SOURCE_1` | `0.6651` | `43.7%` | `-0.1548` | `-0.1506` |
| 3 | `EXT_SOURCE_2` | `0.6549` | `99.8%` | `-0.1592` | `-0.1462` |
| 4 | `CC_UTILIZATION_MEAN_12M` | `0.6383` | `23.1%` | `+0.1535` | `+0.1458` |
| 5 | `CC_UTILIZATION_MEAN` | `0.6291` | `28.0%` | `+0.1359` | `+0.1276` |
| 6 | `CC_DRAWINGS_ATM_MEAN` | `0.6084` | `19.9%` | `+0.1090` | `+0.1133` |
| 7 | `CC_UTILIZATION_MAX` | `0.6084` | `28.0%` | `+0.0982` | `+0.1071` |
| 8 | `CC_BALANCE_MEAN` | `0.6051` | `28.3%` | `+0.0864` | `+0.1041` |
| 9 | `BU_DEBT_TO_CREDIT` | `0.5944` | `82.9%` | `+0.0579` | `+0.0884` |
| 10 | `BU_ACTIVE_RATIO` | `0.5837` | `85.7%` | `+0.0770` | `+0.0778` |

### Top 10 Highly Collinear Feature Pairs (`|r| > 0.95`)

- `FLAG_EMP_PHONE` vs. `DAYS_EMPLOYED_ANOM` (`r = -0.9999`)
- `OBS_30_CNT_SOCIAL_CIRCLE` vs. `OBS_60_CNT_SOCIAL_CIRCLE` (`r = 0.9985`)
- `YEARS_BUILD_AVG` vs. `YEARS_BUILD_MEDI` (`r = 0.9984`)
- `FLOORSMIN_AVG` vs. `FLOORSMIN_MEDI` (`r = 0.9973`)
- `FLOORSMAX_AVG` vs. `FLOORSMAX_MEDI` (`r = 0.9970`)
- `ENTRANCES_AVG` vs. `ENTRANCES_MEDI` (`r = 0.9969`)
- `ELEVATORS_AVG` vs. `ELEVATORS_MEDI` (`r = 0.9962`)
- `COMMONAREA_AVG` vs. `COMMONAREA_MEDI` (`r = 0.9958`)
- `LIVINGAREA_AVG` vs. `LIVINGAREA_MEDI` (`r = 0.9956`)
- `APARTMENTS_AVG` vs. `APARTMENTS_MEDI` (`r = 0.9952`)

## 3. Problems Found (FAIL / WARN Items & Proposed Fixes)

- **[WARN] Check #10 — DAYS_* sign conventions and 365243 sentinel absence:** sentinel_365243_hits=0; past_only_DAYS_gt_0=0; other_DAYS_gt_0={'BU_DAYS_UPDATE_RECENT': (15, 372.0)}
- **[WARN] Check #12 — Outliers (max vs p99.9) and extreme skewness (|skew| > 50):** 8 monetary/ratio cols with |skew| > 50 (out of 38 checked): AMT_INCOME_TOTAL (skew=380.5, max=1.17e+08, p99.9=9e+05), BU_MAX_OVERDUE_AMT (skew=249.6, max=1.16e+08, p99.9=6.11e+05), BU_DEBT_TO_CREDIT (skew=-228.4, max=6.99, p99.9=1.31), CC_PAY_MIN_RATIO_MEAN (skew=221.3, max=4.71e+05, p99.9=955), INS_PAYMENT_RATIO_MEAN (skew=171.7, max=8.48e+03, p99.9=23), BU_TOTAL_OVERDUE_AMT (skew=145.5, max=3.76e+06, p99.9=2.09e+04), BU_CREDIT_SUM_TOTAL (skew=79.6, max=1.02e+09, p99.9=3.25e+07), BU_CREDIT_SUM_MEAN (skew=71.4, max=1.98e+08, p99.9=8.72e+06)
- **[WARN] Check #13 — Highly collinear numeric feature pairs (|r| > 0.95):** 50 pairs with |r| > 0.95; top pairs: FLAG_EMP_PHONE vs DAYS_EMPLOYED_ANOM (r=-0.9999); OBS_30_CNT_SOCIAL_CIRCLE vs OBS_60_CNT_SOCIAL_CIRCLE (r=0.9985); YEARS_BUILD_AVG vs YEARS_BUILD_MEDI (r=0.9984); FLOORSMIN_AVG vs FLOORSMIN_MEDI (r=0.9973); FLOORSMAX_AVG vs FLOORSMAX_MEDI (r=0.9970)
- **[WARN] Check #15 — Trivial accuracy vs F1-threshold accuracy (imbalance check):** trivial_all_zero_acc=0.9193 vs maxF1_model_acc=0.8591 — accuracy is misleading at 8.07% default prevalence; rely on ROC-AUC/PR-AUC
- **[WARN] Check #24 — .gitignore coverage for sensitive/large directories:** missing_patterns=['data/']; covered=['\ufeffdata/', 'models/', '.env', '.venv/', '__pycache__/', '.pytest_cache/', 'mlruns/']; tracked_artifact_dirs_MB={reports: 2.2, notebooks: 1.8, src: 0.36}

**Proposed Fixes & Phase 2 Actions:**
1. **Extreme Skew (`Check #12`, `8` cols with `|skew| > 50`):** Apply `log1p` (or `QuantileTransformer` / `RobustScaler`) and train-fold `p99.9` winsorization inside the CV pipeline for linear models and the Day 9 PyTorch MLP; XGBoost on Day 7 handles monotonic extreme tails natively.
2. **High Collinearity (`Check #13`, `50` pairs with `|r| > 0.95`):** Prune redundant building `_AVG/_MEDI/_MODE` triplets and strongly redundant count/sum pairs via fold-inside feature selection or regularization before SHAP interpretation.
3. **Positive `DAYS_*` Offsets (`Check #10`):** Observed positive values (`> 0`) are `{'BU_DAYS_UPDATE_RECENT': (15, 372.0)}` (past-only violations: `0`). Verify on Day 8 SHAP/feature inspection that `BU_DAYS_UPDATE_RECENT` positive values reflect bureau reporting lags rather than post-origination leakage.
4. **Imbalanced Accuracy Metric (`Check #15`):** Never optimize or report raw accuracy as a primary KPI at `8.07%` prevalence; optimize ROC-AUC, PR-AUC, Brier score, and Day 10 cost-sensitive thresholds.
5. **`.gitignore` UTF-8 BOM (`Check #24`):** Line 1 of `.gitignore` begins with UTF-8 BOM (`\ufeffdata/`), so literal `'data/'` is not matched (`missing_patterns=['data/']`). Save `.gitignore` as UTF-8 **without BOM** before running any `git add`/`git commit` so raw CSVs and parquet files cannot leak.

## 4. What This Audit Cannot Prove & Go / No-Go Decision

- **Scope Limitation:** Because `data/test.parquet` and `data/features_test.parquet` remain strictly locked until Day 11, this audit cannot measure distribution drift or generalization performance on the 15% held-out partition.
- **Decision — GO for Phase 2:** All data-integrity, merge-alignment, schema-parity, and leakage checks passed (`19 PASS`, `5 WARN`, `0 FAIL`: permutation ROC-AUC = `0.5034`, max single-feature AUC = `0.6803 <= 0.75`, `0` pipeline leaks, `0` duplicate/inf/constant columns), and the observed `WARN` items reflect expected skew, collinearity, and scheduled/bureau timestamp behavior rather than pipeline corruption.

## 5. Generated Audit Figures (`reports/`)

- `20_oof_roc_curve.png`
- `21_oof_pr_curve.png`
- `22_oof_calibration_curve.png`
- `23_oof_lift_capture_curve.png`
