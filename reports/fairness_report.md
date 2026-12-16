LendSense is a historical portfolio prototype built on the public Home Credit dataset. It is not validated for real-world credit decisions and must not be used to approve, price or reject actual loans. Final decisions stay with a human.

# LendSense — Day 12 Responsible-AI Fairness & Proxy Audit

**Audit Timestamp:** `2026-12-17T01:42:49` | **Sample Size:** `n = 261,384` (100% Training Out-of-Fold Only) | **Held-Out Test Used:** `False`

## 1. Purpose and Honest Scope
This report documents subgroup differences, calibration behavior, and proxy predictability across sensitive demographic attributes in the **LendSense** credit-risk prototype (built on the historical Home Credit Default Risk dataset). **This is a portfolio demonstration, not a deployed real-world lending system.** Although direct protected and proxy attributes (`CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `NAME_EDUCATION_TYPE`, `CNT_CHILDREN`, plus `SK_ID_CURR` and `TARGET`) were excluded (`DROP_COLS`) before fitting the official tuned XGBoost model, omitting columns alone does not prevent correlated features from reflecting group differences. This audit measures those differences and gaps honestly without altering the model, calibrator, or thresholds.

## 2. Data and Method
- **Data Source & Leakage Isolation:** Strictly training out-of-fold predictions (`models/oof_xgb_calibrated.npy` and raw `models/oof_xgb_tuned.npy`, aligned row-for-row with `data/features_train.parquet`, `n = 261,384`), where every applicant's score was produced by a fold model trained without seeing that row. Held-out test files were never opened.
- **Frozen Policy Rules Audited (`models/policy_thresholds.json`):** `approve` if calibrated `p < 0.131983`, `review` if `0.131983 <= p < 0.290179`, `reject` if `p >= 0.290179` (`C_FN=5.0`, `C_FP=1.0`, `C_REVIEW=0.5`, perfect-review cost idealization). Two-way view contrasts **auto-approved** (`approve`) vs. **not auto-approved** (`review + reject`).
- **Excluded / Small Groups Privacy Rule:** For `CODE_GENDER`, **`2` rows** set to `NaN` on Day 3 (`CODE_GENDER == 'XNA'`) are excluded from the `F`/`M` comparison and noted explicitly. Across all groupings, any subgroup with `n < 1,000` is flagged **`too small to read`** and its rate breakdowns are suppressed.
- **Uncertainty Quantification:** All subgroup point estimates and differences relative to the largest subgroup carry **`1,000`-resample subgroup-stratified bootstrap 95% confidence intervals** (`SEED = 42`).

## 3. Per-Group Metrics: Gender, Age Bands, Intersections & Secondary Groups

### 3A. Gender (`CODE_GENDER`, excluding 2 missing/XNA rows)
| Group | n | Default Rate [95% CI] | Mean Pred | Approve [95% CI] | Review | Reject | Good Blocked (Not Auto-App, y=0) | Good Rejected (y=0) | Defaulters Caught (Recall, y=1) | Reject Prec | Review Prec | ROC-AUC (Cal / Raw) | PR-AUC | ECE (EW) | Cost/App |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `F` | 172,058 | 7.00% [6.89%, 7.13%] | 7.37% | 83.57% [83.40%, 83.75%] | 13.11% | 3.32% | 13.77% [13.61%, 13.94%] | 2.24% [2.17%, 2.31%] | 51.79% [50.91%, 52.67%] | 37.40% | 18.19% | 0.7859 / 0.7868 | 0.2556 | 0.0037 | 0.2552 |
| `M` | 89,324 | 10.13% [9.93%, 10.34%] | 9.42% | 75.85% [75.58%, 76.11%] | 18.61% | 5.54% | 20.20% [19.93%, 20.49%] | 3.73% [3.60%, 3.86%] | 59.24% [58.26%, 60.24%] | 39.52% | 20.48% | 0.7756 / 0.7761 | 0.2985 | 0.0076 | 0.3331 |

### 3B. Age Bands (`age = -DAYS_BIRTH / 365.25`)
| Group | n | Default Rate [95% CI] | Mean Pred | Approve [95% CI] | Review | Reject | Good Blocked (Not Auto-App, y=0) | Good Rejected (y=0) | Defaulters Caught (Recall, y=1) | Reject Prec | Review Prec | ROC-AUC (Cal / Raw) | PR-AUC | ECE (EW) | Cost/App |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `under 30` | 38,621 | 11.42% [11.10%, 11.73%] | 12.30% | 65.00% [64.54%, 65.47%] | 26.35% | 8.65% | 30.64% [30.15%, 31.11%] | 6.18% [5.93%, 6.44%] | 68.82% [67.52%, 70.14%] | 36.72% | 17.78% | 0.7600 / 0.7607 | 0.3065 | 0.0088 | 0.3645 |
| `30-39` | 69,927 | 9.61% [9.40%, 9.85%] | 9.09% | 77.09% [76.79%, 77.37%] | 17.78% | 5.13% | 19.00% [18.72%, 19.30%] | 3.42% [3.28%, 3.55%] | 59.60% [58.46%, 60.78%] | 39.83% | 20.73% | 0.7881 / 0.7888 | 0.3012 | 0.0057 | 0.3140 |
| `40-49` | 65,121 | 7.66% [7.47%, 7.87%] | 7.44% | 83.40% [83.12%, 83.67%] | 13.22% | 3.38% | 13.70% [13.44%, 13.97%] | 2.23% [2.12%, 2.35%] | 51.62% [50.24%, 52.99%] | 39.05% | 19.93% | 0.7878 / 0.7884 | 0.2729 | 0.0026 | 0.2720 |
| `50-59` | 57,854 | 6.09% [5.90%, 6.29%] | 6.46% | 87.06% [86.79%, 87.34%] | 10.70% | 2.24% | 10.83% [10.56%, 11.09%] | 1.48% [1.37%, 1.58%] | 45.39% [43.69%, 47.13%] | 37.79% | 17.94% | 0.7751 / 0.7762 | 0.2243 | 0.0040 | 0.2338 |
| `60 and over` | 29,861 | 4.88% [4.63%, 5.12%] | 4.76% | 93.25% [92.97%, 93.54%] | 5.94% | 0.82% | 5.74% [5.46%, 6.02%] | 0.54% [0.46%, 0.62%] | 26.51% [24.39%, 28.86%] | 37.30% | 16.64% | 0.7410 / 0.7420 | 0.1599 | 0.0033 | 0.2140 |

### 3C. Intersection: Gender x Age Band
| Group | n | Default Rate | Approve Rate | Review Rate | Reject Rate | Good Blocked (y=0) | Defaulters Caught (y=1) | ROC-AUC (Cal) | Cost/App |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `F | under 30` | 21,996 | 10.62% | 67.65% | 24.72% | 7.63% | 28.25% | 66.88% | 0.7654 | 0.3482 |
| `F | 30-39` | 42,574 | 8.71% | 79.14% | 16.40% | 4.45% | 17.31% | 57.99% | 0.7923 | 0.2923 |
| `F | 40-49` | 42,126 | 6.72% | 85.58% | 11.57% | 2.84% | 11.96% | 48.53% | 0.7857 | 0.2481 |
| `F | 50-59` | 41,929 | 5.06% | 88.69% | 9.48% | 1.83% | 9.69% | 41.66% | 0.7671 | 0.2069 |
| `F | 60 and over` | 23,433 | 4.50% | 93.75% | 5.49% | 0.76% | 5.34% | 25.62% | 0.7360 | 0.1996 |
| `M | under 30` | 16,624 | 12.47% | 61.50% | 28.51% | 9.99% | 33.87% | 71.01% | 0.7518 | 0.3861 |
| `M | 30-39` | 27,352 | 11.02% | 73.90% | 19.91% | 6.19% | 21.71% | 61.57% | 0.7792 | 0.3477 |
| `M | 40-49` | 22,995 | 9.39% | 79.40% | 16.24% | 4.36% | 16.97% | 55.67% | 0.7836 | 0.3157 |
| `M | 50-59` | 15,925 | 8.81% | 82.76% | 13.93% | 3.30% | 13.97% | 51.03% | 0.7749 | 0.3045 |
| `M | 60 and over` | 6,428 | 6.25% | 91.40% | 7.56% | 1.04% | 7.25% | 28.86% | 0.7477 | 0.2665 |

### 3D. Secondary Descriptive Groups (Education, Family Status, Children)
#### Education (`NAME_EDUCATION_TYPE`)
| Group | n | Default Rate | Approve Rate | Review Rate | Reject Rate | Good Blocked (y=0) | Defaulters Caught (y=1) | ROC-AUC (Cal) | Cost/App |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Secondary / secondary special` | 185,640 | 8.92% | 78.88% | 16.45% | 4.66% | 17.60% | 57.00% | 0.7812 | 0.3024 |
| `Higher education` | 63,584 | 5.39% | 87.90% | 9.97% | 2.13% | 10.26% | 44.34% | 0.7844 | 0.2141 |
| `Incomplete higher` | 8,802 | 8.55% | 76.08% | 18.76% | 5.16% | 20.69% | 58.43% | 0.7722 | 0.3048 |
| `Lower secondary` | 3,225 | 10.85% | 74.26% | 19.81% | 5.92% | 21.98% | 56.57% | 0.7602 | 0.3713 |
| `Academic degree` | 133 | *too small to read (< 1,000)* | — | — | — | — | — | — | — |

#### Family Status (`NAME_FAMILY_STATUS`)
| Group | n | Default Rate | Approve Rate | Review Rate | Reject Rate | Good Blocked (y=0) | Defaulters Caught (y=1) | ROC-AUC (Cal) | Cost/App |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Married` | 167,010 | 7.55% | 82.03% | 14.25% | 3.72% | 15.04% | 53.90% | 0.7892 | 0.2686 |
| `Single / not married` | 38,613 | 9.91% | 75.52% | 18.72% | 5.76% | 20.55% | 60.20% | 0.7743 | 0.3256 |
| `Civil marriage` | 25,315 | 9.97% | 76.69% | 17.96% | 5.36% | 19.33% | 59.29% | 0.7806 | 0.3242 |
| `Separated` | 16,832 | 8.03% | 82.61% | 13.91% | 3.48% | 14.42% | 51.44% | 0.7756 | 0.2852 |
| `Widow` | 13,612 | 5.83% | 88.61% | 9.36% | 2.03% | 9.66% | 39.42% | 0.7535 | 0.2368 |
| `Unknown` | 2 | *too small to read (< 1,000)* | — | — | — | — | — | — | — |

#### Parental Status (`CNT_CHILDREN > 0`)
| Group | n | Default Rate | Approve Rate | Review Rate | Reject Rate | Good Blocked (y=0) | Defaulters Caught (y=1) | ROC-AUC (Cal) | Cost/App |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_children` | 183,029 | 7.70% | 82.05% | 14.14% | 3.81% | 14.99% | 53.42% | 0.7828 | 0.2737 |
| `has_children` | 78,355 | 8.94% | 78.31% | 16.97% | 4.71% | 18.11% | 58.14% | 0.7887 | 0.3008 |

Figures: `reports/50_zone_shares_by_gender_age.png`, `reports/51_error_rates_by_group.png`.

## 4. Gap Summary and Plain-Language Reading

### 4A. Gender Gaps (`M` vs. Reference `F`)
Reference group: **`F`** (`n = 172,058`). `*` indicates the 95% bootstrap interval excludes zero (`excludes_one` for DIR).

| Group vs. Reference | Disparate Impact Ratio | Approval Gap (DP) | Blocked Good Gap (y=0) | Rejected Good Gap (y=0) | Defaulters Caught Gap (EOp) | Cost Gap / App |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M` | 0.908 [0.904, 0.911] * | -7.72 pp [-8.05, -7.39] * | +6.43 pp [+6.13, +6.74] * | +1.49 pp [+1.34, +1.64] * | +7.45 pp [+6.07, +8.78] * | +0.0779 [+0.0703, +0.0857] * |

### 4B. Age Band Gaps (vs. Reference Largest Band)
Reference group: **`30-39`** (`n = 69,927`). `*` indicates the 95% bootstrap interval excludes zero (`excludes_one` for DIR).

| Group vs. Reference | Disparate Impact Ratio | Approval Gap (DP) | Blocked Good Gap (y=0) | Rejected Good Gap (y=0) | Defaulters Caught Gap (EOp) | Cost Gap / App |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `under 30` | 0.843 [0.837, 0.850] * | -12.09 pp [-12.62, -11.51] * | +11.63 pp [+11.09, +12.17] * | +2.76 pp [+2.49, +3.07] * | +9.23 pp [+7.52, +10.94] * | +0.0505 [+0.0388, +0.0618] * |
| `40-49` | 1.082 [1.076, 1.087] * | +6.31 pp [+5.88, +6.72] * | -5.31 pp [-5.70, -4.91] * | -1.19 pp [-1.37, -1.00] * | -7.97 pp [-9.79, -6.15] * | -0.0420 [-0.0524, -0.0319] * |
| `50-59` | 1.129 [1.124, 1.135] * | +9.97 pp [+9.56, +10.38] * | -8.17 pp [-8.57, -7.78] * | -1.93 pp [-2.12, -1.77] * | -14.21 pp [-16.18, -12.19] * | -0.0802 [-0.0903, -0.0703] * |
| `60 and over` | 1.210 [1.204, 1.216] * | +16.15 pp [+15.76, +16.58] * | -13.26 pp [-13.67, -12.86] * | -2.88 pp [-3.03, -2.70] * | -33.08 pp [-35.63, -30.58] * | -0.1000 [-0.1131, -0.0875] * |

### Plain-Language Reading & Fundamental Metric Trade-Off
- **What the gaps show:** Observed default base rates differ meaningfully across groups in the historical training data (`M` `10.13%` vs. `F` `7.00%`; age bands range from `4.88%` for `60 and over` to `11.42%` for `under 30`). Because the frozen single-threshold policy maps calibrated risk scores uniformly across all applicants, higher-default-rate groups receive lower auto-approval rates (`M` vs. `F`: `-7.72 pp`, DIR `0.908`; age approval spread `28.24 pp`), higher rates of good customers blocked/reviewed (`M` vs. `F`: `+6.43 pp`), and higher defaulter capture recall (`M` vs. `F`: `+7.45 pp`).
- **Why one gap does not automatically prove a model defect (impossibility trade-off):** By the Chouldechova / Kleinberg impossibility theorem for risk scores, whenever true base default rates differ between two groups and predictions are less than oracle-perfect, **calibration within groups, equal approval rates (demographic parity), and equal false-positive/false-negative error rates (equalized odds) cannot all hold simultaneously**. Choosing one single threshold across well-calibrated probabilities optimizes **within-group calibration** (equal meaning of a 20% predicted risk score across groups) while necessarily leaving gaps in approval rates, false-positive shares, and recall.

Figures: `reports/53_gap_summary.png`.

## 5. Within-Group Calibration (5-Bin Quantile & 10-Bin Equal-Width ECE)
| Group | n | Mean Pred | Observed Default Rate | Calibration-in-Large Diff | ECE (10 Equal-Width) | ECE (5 Quantile) | Max 5-Bin Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gender: `F` | 172,058 | 7.37% | 7.00% | -0.37 pp | 0.0037 | 0.0039 | 0.85 pp |
| Gender: `M` | 89,324 | 9.42% | 10.13% | +0.71 pp | 0.0076 | 0.0071 | 1.05 pp |
| Age: `under 30` | 38,621 | 12.30% | 11.42% | -0.88 pp | 0.0088 | 0.0088 | 2.40 pp |
| Age: `30-39` | 69,927 | 9.09% | 9.61% | +0.53 pp | 0.0057 | 0.0060 | 1.30 pp |
| Age: `40-49` | 65,121 | 7.44% | 7.66% | +0.22 pp | 0.0026 | 0.0027 | 0.50 pp |
| Age: `50-59` | 57,854 | 6.46% | 6.09% | -0.37 pp | 0.0040 | 0.0047 | 0.75 pp |
| Age: `60 and over` | 29,861 | 4.76% | 4.88% | +0.12 pp | 0.0033 | 0.0042 | 0.75 pp |

Within-group expected calibration error stays low across every gender and age group (`ECE_ew` ranges from `0.0026` to `0.0088`), confirming that calibrated risk scores correspond closely to observed default rates inside each subgroup (closest to satisfying predictive parity / calibration-within-groups, see `reports/52_calibration_by_group.png`).

## 6. Proxy Study Results (205 Model Inputs Only)
- **Predicting Excluded Gender (`M` vs. `F`, 3-fold OOF):** **`ROC-AUC = 0.8961`** (`CV mean = 0.8961 +/- 0.0009`). Top gain proxies: `FLAG_OWN_CAR` (26.7%), `OCCUPATION_TYPE` (10.8%), `FLAG_DOCUMENT_8` (7.2%), `OWN_CAR_AGE` (5.8%), `REG_CITY_NOT_WORK_CITY` (3.3%).
- **Predicting Excluded Age Band (`under 30` vs. `30+`, 3-fold OOF):** **`ROC-AUC = 0.9620`** (`CV mean = 0.9620 +/- 0.0006`). Top gain proxies: `DAYS_EMPLOYED` (11.1%), `DAYS_ID_PUBLISH` (10.2%), `NAME_HOUSING_TYPE` (5.6%), `AMT_GOODS_PRICE` (5.1%), `BU_DAYS_CREDIT_OLDEST` (5.1%).
- **Spearman Rank Correlations with Official OOF Score:** calibrated risk vs. age (years) **`rho = -0.2685`**; vs. `under 30` (`0/1`) **`rho = +0.2103`**; vs. binary gender (`M=1, F=0`) **`rho = +0.1167`** (raw risk vs. age `rho = -0.2689`, raw vs. gender `rho = +0.1167`).
- **Interpretation:** Both proxy AUCs are substantially above `0.50`, demonstrating empirically that dropping `CODE_GENDER` and `DAYS_BIRTH` removes direct attribute usage while correlated vehicle ownership, external bureau scores, document flags, and employment tenure still encode strong signal associated with demographic attributes (`reports/54_proxy_auc.png`).

| Rank | Predict Gender (`M` vs `F`) Feature | Gain Share | Predict Age `< 30` Feature | Gain Share |
| ---: | --- | ---: | --- | ---: |
| 1 | `FLAG_OWN_CAR` | 26.68% | `DAYS_EMPLOYED` | 11.10% |
| 2 | `OCCUPATION_TYPE` | 10.75% | `DAYS_ID_PUBLISH` | 10.19% |
| 3 | `FLAG_DOCUMENT_8` | 7.20% | `NAME_HOUSING_TYPE` | 5.56% |
| 4 | `OWN_CAR_AGE` | 5.77% | `AMT_GOODS_PRICE` | 5.10% |
| 5 | `REG_CITY_NOT_WORK_CITY` | 3.31% | `BU_DAYS_CREDIT_OLDEST` | 5.08% |
| 6 | `AMT_INCOME_TOTAL` | 2.19% | `EXT_SOURCE_1` | 4.35% |
| 7 | `EXT_SOURCE_1` | 2.06% | `PA_AMT_APPLICATION_MAX` | 3.94% |
| 8 | `BU_BUREAU_LOANS` | 1.40% | `CC_N_RECORDS` | 2.09% |
| 9 | `BU_CREDIT_SUM_MEAN` | 1.31% | `REG_CITY_NOT_LIVE_CITY` | 2.09% |
| 10 | `ORGANIZATION_TYPE` | 1.24% | `DAYS_REGISTRATION` | 2.04% |

## 7. Governance & Remediation Options (Documented Only — NOT Applied)
- **Collect & verify richer coverage on under-represented subgroups:** Expand data collection or human review feedback loops on small categories flagged `too small to read` (`n < 1,000`) before forming policy expectations.
- **Production monitoring & drift alerting (Day 24):** Track subgroup approval rates, within-group ECE, and error-rate differences continuously alongside overall drift.
- **Legal & compliance review of decision thresholds & proxy features:** Review credit-policy tradeoffs (`C_FN / C_FP` and review capacity) and proxy feature rationale (`OWN_CAR_AGE`, `EXT_SOURCE_*`, occupation/industry) with risk governance and counsel.
- **Periodic within-group calibration audits:** Re-check group calibration whenever underlying underwriting populations shift.
- **Legal constraints on attribute-aware remedies:** Using protected attributes directly in scoring or applying group-specific decision thresholds is restricted or prohibited under fair-lending laws in many jurisdictions (e.g., ECOA / Regulation B) and could only be considered under explicit legal counsel (e.g., legitimate Special Purpose Credit Programs).

## 8. Limitations
- This audit analyzes 5-fold out-of-fold predictions on the historical 85% training split (`n = 261,384`); future populations could exhibit different feature relationships.
- Gender is restricted to the binary `F`/`M` coding present in the source table (`2` unspecified/`XNA` rows excluded after Day 3 cleaning).
- Discretizing age into 10-year bands simplifies continuous life-stage variation.
- Historical `TARGET` default outcomes themselves reflect past underwriting approvals, pricing, and servicing decisions (historical underwriting selection effects in observed outcomes).
- All metrics and proxy AUCs quantify statistical associations rather than causal relationships or legal compliance determinations.

## 9. Five-Line Executive Summary (For README)
1. Audited Day 10 calibrated XGBoost OOF predictions (`n = 261,384`, frozen thresholds `[0.1320, 0.2902)`) across gender, age, family/education, and intersections without touching held-out data.
2. Observed default base-rate differences (`M` 10.13% vs. `F` 7.00%; age bands 4.88%–11.42%) correspond to approval gaps (-7.72 pp for `M`; 28.24 pp range across age) and blocked-good / recall gaps.
3. Because base rates differ across groups, calibration within groups holds closely (`ECE_ew` `0.0026`–`0.0088`) while approval and error rates necessarily trade off under a single threshold.
4. Dropping protected columns did not remove demographic signal: 3-fold XGBoost proxies predicted gender (`OOF ROC-AUC = 0.8961`) and age `< 30` (`OOF ROC-AUC = 0.9620`) from the 205 non-sensitive model inputs alone.
5. Results are strictly descriptive (`differences` / `associations`, no causal claims or post-hoc model changes); tiny groups `< 1,000` are suppressed as `too small to read`.
