# LendSense — Day 11 Synthetic Applicant Explanation Demo

> **Privacy & Interpretation Notice:** Every profile below is **100% synthetic** — built from 100%-train column medians and modes and then edited manually (zero real applicant rows or `SK_ID_CURR` identifiers). All feature contributions (`phi`) are expressed in **log-odds of the RAW XGBoost model** (`bias + sum(contribs) = raw_margin`, verified within `1e-4`), NOT calibrated probability space, and represent **statistical associations** learned by the model rather than causal reasons.

## Case 1: Synthetic Typical Applicant (Train Medians & Modes)
- **Profile Description:** All numeric features set to training medians and all categoricals to training modes.
- **Raw Score (`margin` -> `p_raw`):** `-3.3568` log-odds (base `-2.4391`) -> `3.3672%`
- **Calibrated Probability & Decision:** **`3.29%`** | Risk Band: `low` | Policy Action: **`approve`**
- **Additivity Check (`|sum(phi) + bias - margin|`):** `3.46e-06` (`<= 1e-4`)

| Rank | Feature | Friendly Meaning | Value | Log-Odds Contrib | Direction |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `EXT_SOURCE_1` | External Risk Score 1 | `0.5055` | `-0.2076` | lowers risk |
| 2 | `EXT_SOURCE_2` | External Risk Score 2 | `0.5660` | `-0.1591` | lowers risk |
| 3 | `EXT_SOURCE_3` | External Risk Score 3 | `0.5353` | `-0.1495` | lowers risk |
| 4 | `OWN_CAR_AGE` | Age of Applicant's Vehicle (Years) | `9.0000` | `-0.1437` | lowers risk |
| 5 | `TERM` | Implied Loan Term (Credit / Annuity Months) | `20.0000` | `+0.1164` | raises risk |

## Case 2: Synthetic High Credit Card Utilization & ATM Cash Drawings
- **Profile Description:** Typical profile edited with CC_UTILIZATION_MEAN_12M=0.92, CC_UTILIZATION_MAX=1.05, CC_ATM_SHARE_MEAN=0.55, CC_DRAWINGS_ATM_MEAN=15000, CC_BALANCE_MEAN=120000.
- **Raw Score (`margin` -> `p_raw`):** `-2.2279` log-odds (base `-2.4391`) -> `9.7274%`
- **Calibrated Probability & Decision:** **`10.48%`** | Risk Band: `low` | Policy Action: **`approve`**
- **Additivity Check (`|sum(phi) + bias - margin|`):** `3.46e-06` (`<= 1e-4`)

| Rank | Feature | Friendly Meaning | Value | Log-Odds Contrib | Direction |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `CC_DRAWINGS_ATM_MEAN` | Mean Credit Card ATM Cash Drawings | `15,000.0` | `+0.6344` | raises risk |
| 2 | `CC_UTILIZATION_MEAN_12M` | Mean Credit Card Utilization (Last 12 Months) | `0.9200` | `+0.2632` | raises risk |
| 3 | `EXT_SOURCE_1` | External Risk Score 1 | `0.5055` | `-0.2224` | lowers risk |
| 4 | `OWN_CAR_AGE` | Age of Applicant's Vehicle (Years) | `9.0000` | `-0.1507` | lowers risk |
| 5 | `EXT_SOURCE_2` | External Risk Score 2 | `0.5660` | `-0.1312` | lowers risk |

## Case 3: Synthetic Late Installments & Weak External Risk Scores
- **Profile Description:** Typical profile edited with EXT_SOURCE_1/2/3 ~ 0.18-0.19, INS_DPD_MEAN_365D=12.0, INS_LATE_SHARE_365D=0.60, PA_REFUSED_RATIO=0.67, DAYS_EMPLOYED=-180.
- **Raw Score (`margin` -> `p_raw`):** `-0.5924` log-odds (base `-2.4391`) -> `35.6085%`
- **Calibrated Probability & Decision:** **`33.53%`** | Risk Band: `high` | Policy Action: **`reject`**
- **Additivity Check (`|sum(phi) + bias - margin|`):** `3.07e-07` (`<= 1e-4`)

| Rank | Feature | Friendly Meaning | Value | Log-Odds Contrib | Direction |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `EXT_SOURCE_2` | External Risk Score 2 | `0.1800` | `+0.5243` | raises risk |
| 2 | `EXT_SOURCE_3` | External Risk Score 3 | `0.1900` | `+0.4716` | raises risk |
| 3 | `EXT_SOURCE_1` | External Risk Score 1 | `0.1800` | `+0.2955` | raises risk |
| 4 | `INS_DPD_MEAN_365D` | Mean Installment Days Past Due (Last 365 Days) | `12.0000` | `+0.2736` | raises risk |
| 5 | `PA_REFUSED_RATIO` | Share of Refused Prior Applications | `0.6700` | `+0.1718` | raises risk |
