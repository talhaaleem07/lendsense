# LendSense — Day 3 Cleaning & Train/Test Split Summary

**Source:** `data/application_train.csv`  
**Split Configuration:** `train_test_split(df, test_size=0.15, stratify=df["TARGET"], random_state=42)` (`SEED = 42`, matching Day 2 EDA)  
**Outputs:** `data/train.parquet` (`19,425,474` bytes) and `data/test.parquet` (`4,007,584` bytes), compressed with `pyarrow`

> **Hold-Out Lock Policy:** `data/test.parquet` is **locked until Day 11**. Beyond the single post-export structural verification reported below (shape, `TARGET` prevalence, `SK_ID_CURR` disjointness, and sentinel absence), the held-out test set must not be read, inspected, or used for any preprocessing, feature engineering, model selection, or hyperparameter tuning until final Day 11 evaluation.

## 1. Split Shapes, Alignment & Class Balance

| Partition | Shape | Share of Full | Default Rate (`TARGET = 1`) | Delta vs. Full |
| --- | --- | --- | --- | --- |
| Full (`application_train.csv`) | `(307,511, 122)` | `100.00%` | `8.0729%` | `—` |
| Train (`data/train.parquet`) | `(261,384, 123)` | `85.00%` | `8.0728%` | `0.0001 pp` |
| Held-out Test (`data/test.parquet`) | `(46,127, 123)` | `15.00%` | `8.0734%` | `0.0005 pp` |

- **Column count change:** `122 -> 123` (`+1` added binary indicator `DAYS_EMPLOYED_ANOM`; zero rows or existing columns dropped).
- **Day 2 `SK_ID_CURR` split match:** `True` (cleaned split produces identical train/test `SK_ID_CURR` sets to Day 2 EDA).
- **Train/Test `SK_ID_CURR` overlap:** `0`.
- **Remaining `DAYS_EMPLOYED == 365243` or `CODE_GENDER == "XNA"`:** `0` across both partitions (`46,882` `ORGANIZATION_TYPE == "XNA"` rows preserved on train as a valid category).

## 2. Stateless Cleaning Rules & Affected Train Rows

All cleaning rules in `src/data.py` are strictly row-independent (stateless) so zero held-out distribution information leaks into preprocessing. Stateful transforms (median imputation, `p99.9` winsorization caps, scaling, and categorical rare-level grouping/encoding) are deferred to CV training folds starting Day 4.

| Rule | Column(s) & Action | Train Rows Touched (`n = 261,384`) | Rationale |
| --- | --- | --- | --- |
| `days_employed_sentinel` | `DAYS_EMPLOYED == 365243 -> NaN`, add `DAYS_EMPLOYED_ANOM` (`0/1`) | `46,882` (`17.94%`) | Removes ~1,000.7-yr pensioner/unemployed sentinel while preserving its strong predictive signal (`5.38%` vs. `8.66%` default rate). |
| `code_gender_xna` | `CODE_GENDER == "XNA" -> NaN` | `2` (`0.0008%`) | Converts unspecified gender token to missing without dropping rows; `CODE_GENDER` remains excluded from model features and kept for Day 12 fairness audit. |
| `own_car_age_impossible` | `OWN_CAR_AGE < 0` or `> (-DAYS_BIRTH / 365.25) -> NaN` | `3,190` (`1.22%`) | Removes vehicle ages exceeding the applicant's lifetime (data-entry artifacts up to 91 yrs) without data-derived percentile clipping. |
| Domain bounds (`DAYS_*`, `AMT_*`, `CNT_*`, `EXT_SOURCE_*`) | Non-negative `DAYS_BIRTH`, future `DAYS_* > 0`, `AMT_* <= 0`, `CNT_CHILDREN < 0`, `CNT_FAM_MEMBERS <= 0`, `EXT_SOURCE_*` outside `[0, 1]` -> `NaN` | `0` | Stateless physical/domain schema safeguards recommended in Day 2 EDA (`reports/eda_findings.md`). |
| `ORGANIZATION_TYPE == "XNA"` | **Kept unchanged** as normal category | `46,882` preserved | Validly encodes Pensioner/Unemployed cohort (100% aligned with `DAYS_EMPLOYED_ANOM`). |
