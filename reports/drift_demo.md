# LendSense Demo Drift Demonstration (`demo/applications.json`, N=100)

Computed strictly in memory using the frozen XGBoost + Isotonic calibrator (`models/xgb_final.json`, `models/calibrator_isotonic.joblib`) and `models/drift_reference.json` (`n_reference_rows=261,384`). Zero real-schema writes occurred.

## Honest Interpretation

Live and demo applicants supply only ~13 of the 205 model features (with Pakistani PKR-denominated loan/income ranges and synthetic bureau/slip fields), while the remaining features are `NaN`. Consequently, **large PSI values (`>= 0.25`) are expected** on the synthetic demo corpus and prove that the PSI monitor detects distribution shift relative to the Home Credit training reference — they are not evidence of a model bug.

## Zone Mix (Frozen Thresholds `13.2%` / `29.0%`)

| Zone | Demo Count (`N=100`) | Demo Share | Reference OOF Share (`N=261,384`) |
|---|---:|---:|---:|
| Low (`< 13.2%`) | 17 | 17.00% | 80.93% |
| Medium (`13.2%–29.0%`) | 65 | 65.00% | 14.99% |
| High (`>= 29.0%`) | 18 | 18.00% | 4.08% |

## Calibrated Score & Monitored Feature PSI (Policy Rule `R-11.1`: `warn >= 0.10`, `alert >= 0.25`)

- **Overall drift status:** `alert` (`sample_size=100`)

| Feature / Score | PSI | Status | Missing Count | Top Contributing Bin |
|---|---:|---|---:|---|
| `calibrated_probability` | 4.7551 | `alert` | 0 | `[0.2022, 1]` (ref=0.1019, cur=0.6200) |
| `EXT_SOURCE_1` | 5.6052 | `alert` | 0 | `missing` (ref=0.5632, cur=0.0000) |
| `EXT_SOURCE_2` | 0.2165 | `warn` | 0 | `[8.174e-08, 0.2156]` (ref=0.0998, cur=0.0300) |
| `EXT_SOURCE_3` | 1.7935 | `alert` | 0 | `missing` (ref=0.1987, cur=0.0000) |
| `CC_UTILIZATION_MEAN_12M` | 10.3824 | `alert` | 0 | `missing` (ref=0.7692, cur=0.0000) |
| `INS_LATE_SHARE_365D` | 3.0627 | `alert` | 0 | `missing` (ref=0.2941, cur=0.0000) |
| `PA_N_REFUSED` | 0.7654 | `alert` | 0 | `[3, 58]` (ref=0.1009, cur=0.0000) |
| `BU_BUREAU_LOANS` | 1.9054 | `alert` | 0 | `[11, 94]` (ref=0.1047, cur=0.0000) |
| `BU_N_ACTIVE` | 0.3968 | `alert` | 0 | `[4, 32]` (ref=0.1516, cur=0.0100) |
| `AMT_CREDIT` | 2.5331 | `alert` | 0 | `[4.5e+04, 1.8e+05]` (ref=0.1079, cur=0.0000) |
| `AMT_INCOME_TOTAL` | 8.2175 | `alert` | 0 | `[2.7e+05, 1.17e+08]` (ref=0.1236, cur=1.0000) |
| `AMT_ANNUITY` | 0.4305 | `alert` | 0 | `[4.595e+04, 2.58e+05]` (ref=0.1010, cur=0.3400) |
| `DAYS_EMPLOYED` | 1.9079 | `alert` | 0 | `missing` (ref=0.1794, cur=0.0000) |
| `CREDIT_INCOME` | 8.2854 | `alert` | 0 | `[0.004808, 1.332]` (ref=0.1000, cur=1.0000) |
| `ANNUITY_INCOME` | 7.3519 | `alert` | 0 | `[0.0002239, 0.08]` (ref=0.1028, cur=0.9300) |
| `TERM` | 4.8163 | `alert` | 0 | `[19.54, 20]` (ref=0.1097, cur=0.0000) |
| `BU_ACTIVE_RATIO` | 0.5945 | `alert` | 13 | `[0.125, 0.25]` (ref=0.1270, cur=0.0100) |
