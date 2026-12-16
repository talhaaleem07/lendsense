# LendSense — Phase 2 Gate Audit (Days 7–12)

**Gate Status:** **GO (with minor documentation remediation)** (`22 PASS`, `1 WARN`, `0 FAIL` out of `23` checks)  
**Audit Scope:** Read-only independent verification of Days 7–12 artifacts, OOF arrays, Optuna sqlite database, frozen SHA-256 hashes, timestamps, fairness subgroup/proxy recomputations, privacy/SK_ID_CURR token scan, read-only git hygiene, and 50 pytest checks. `data/test.parquet` and `data/features_test.parquet` were **never loaded**.  
**Runtime / Peak RSS:** `121.0s` / `1414.5 MB`

## 1. Phase 2 Gate Audit Checklist
| # | Check | Result | Evidence |
| ---: | --- | :---: | --- |
| 1 | Artifact existence and loadability | **PASS** | checked=58, missing=[], empty=[], load_errors=[], xgb_final_trees=1677 |
| 2 | Frozen SHA-256 integrity | **PASS** | verified=8/8, mismatches=[] |
| 3 | cv_folds.npy & cross-summary alignment | **PASS** | counts=[52277, 52277, 52277, 52277, 52276], max_fold_rate_diff=0.0015pp (<=0.2pp), lr_oof_fold_diff=0.00e+00, mismatches=[] |
| 4 | OOF array bounds, NaN check & mean calibration | **PASS** | bad=[], default_rate=0.08073; means: lr_day4=0.08077, lr_bureau=0.08077, lr_full=0.08074, xgb_day7=0.08018, xgb_tuned=0.08021, mlp=0.08750, xgb_calibrated=0.08073 (mlp_diff=0.0068, xgb_cal_diff=0.000007) |
| 5 | Independent CV ROC-AUC/PR-AUC recompute | **PASS** | Logistic Regression + all tables=0.7693+/-0.0034 (PR=0.2532); XGBoost=0.7856+/-0.0040 (PR=0.2772); XGBoost (tuned)=0.7861+/-0.0040 (PR=0.2775); PyTorch MLP=0.7685+/-0.0046 (PR=0.2560) | max_json_diff <= 1e-4: True |
| 6 | Paired deltas & folds 0-2 vs 3-4 optimism check | **PASS** | XGB7-LR ROC=+0.0163 | MLP-XGB8 ROC=-0.0176 | XGB8-XGB7 all=+0.0005, folds0-2=+0.0005 (PR=+0.0007), untouched folds3-4=+0.0004 (PR=-0.0004) — confirms tiny honest tuning gain |
| 7 | Calibration metrics & CV procedure replication | **PASS** | Raw Brier=0.066074/ECE_ew=0.00252 -> IsoCV Brier=0.066078/ECE_ew=0.00047 (LL 0.237604->0.237845, ECE_ef 0.00340->0.00083); replicated_4fold_cv_max_diff=0.00e+00 |
| 8 | Optuna study folds 0-2 lock & trial counts | **PASS** | sqlite_trials=40 (complete=30, pruned=10, fail=0), steps=[0, 1, 2], folds34_touched=False, fold34_cols_in_csv=False, max_mean_err=4.01e-07 (<1e-5 from 6-dec JSON rounding) |
| 9 | Early-stopping 90/10 inner split isolation (XGB & MLP) | **PASS** | folds_checked=5, index_overlaps=0, size_mismatches=0 |
| 10 | Permutation sanity test (Fold 0 reduced XGBoost) | **PASS** | permuted_ROC_AUC=0.5055 (pass band [0.49, 0.51], fail >0.52), unshuffled_ref_AUC=0.7818 |
| 11 | Policy honesty & OOF cost recompute | **PASS** | recomputed_cost=0.281798 (stored=0.281798, expected=0.281798), approve=80.93% (def=4.49%), review=14.99% (def=19.16%), reject=4.08% (def=38.39%), 4fold_cv_fit=True, cv_folds_over_15pct=['fold_0=0.1649', 'fold_2=0.1577'] |
| 12 | Test-set discipline, timestamps & lock verification | **PASS** | unexpected_code_readers=[], frozen_newer_than_lock=[], single_eval_ok=True, model_affecting_modified_after_lock=[], code_refs={'src\\audit_phase1.py': [1157, 1261], 'src\\audit_phase2.py': [825, 836, 1476], 'src\\data.py': [28], 'src\\features.py': [506], 'src\\final_eval.py': [90, 382], 'tests\\test_fairness.py': [189, 190, 191], 'tests\\test_final.py': [107]}, comment_doc_only_refs={'src\\baseline.py': [3, 401], 'src\\build_features.py': [8, 9], 'src\\fairness.py': [9]}; post_lock_expected=['src/audit_phase2.py', 'src/fairness.py', 'tests/test_fairness.py', 'models/fairness_summary.json', 'models/shap_global.json', 'reports/43_shap_global_top20.png', 'reports/50_zone_shares_by_gender_age.png', 'reports/51_error_rates_by_group.png', 'reports/52_calibration_by_group.png', 'reports/53_gap_summary.png', 'reports/54_proxy_auc.png', 'reports/60_phase2_cv_fold_roc_auc.png', 'reports/61_phase2_train_cv_test_roc_auc.png', 'reports/claims_ledger.md', 'reports/explain_demo.md', 'reports/fairness_report.md', 'reports/phase2_audit.md', 'reports/results.md'] |
| 13 | Test results internal arithmetic (JSON only) | **PASS** | zone_sum=46127==46127, def_sum=3724, cost_recomp=0.275630 (diff=0.00e+00), all_7_CIs_contain_pt=True, cutoff_cm_max_err=0.00e+00 |
| 14 | final_model_meta.json schema, DROP_COLS & n_estimators | **PASS** | features_match=True (205), leaked_drop_cols=[], cats_match=True (13), n_estimators=1677 == round(1676.2)+1 |
| 15 | xgb_final.json 20k train scoring & train/CV/test gap | **PASS** | 20k mean=0.08118 (y_20k=0.08215), det_diff=0.0e+00, 20k_in_sample_AUC=0.8476, full_train_AUC=0.8387, CV_AUC=0.7861, Test_AUC=0.7897, train-test_gap=+0.0489 (<=0.20) |
| 16 | SHAP additivity, top-5 sort & rank corr vs gain | **PASS** | 1k max_add_err=1.70e-05 (<=1e-4), synth_top5_sorted=True, Spearman vs total_gain=0.9474, vs avg_gain=0.8286 |
| 17 | Isotonic monotonicity & apply_policy parity | **PASS** | 10001pt_monotone=True, bounded_[0,1]=True, thresholds_ordered=True, max_share_diff=0.00e+00 |
| 18 | Independent pandas fairness recompute & language check | **PASS** | gender_sum=261382+excl(2)=261384, age_sum=261384, max_point_diff=0.00e+00 (<1e-6), small_groups_suppressed=True, accusatory_hits=[], report_tables_match=True |
| 19 | Cross-document number consistency & README Days 1-12 | **PASS** | missing_readme_days=[], missing_readme_tokens=[], missing_results_tokens=[], recomputed_MLP_CV_PR=0.2560==0.2560 |
| 20 | Pytest full suite execution & day mapping | **PASS** | 50 passed, 1 warning in 58.20s (60.7s); mapped 8 test modules covering Days 3-12 |
| 21 | Privacy & SK_ID_CURR token scan | **PASS** | scanned=31 files against 261,384 train IDs; raw_df_head_sample_dumps=0, suspicious_non_agg_id_dumps=[], aggregate_count_collisions=67 |
| 22 | Read-only git hygiene, .gitignore BOM & secrets | **PASS** | tracked=64, bad_tracked=[], >5MB=[], ignored=7/7, gitignore_BOM=False, secret_hits=0 ([]), largest_tracked_KB=[('notebooks/01_eda.ipynb', 1839.4), ('reports/05_categorical_risk.png', 370.0), ('reports/06_numeric_kde_by_target.png', 313.1), ('reports/09_multicollinearity_heatmap.png', 264.6), ('reports/08_ratio_features_deciles.png', 220.2)], uncommitted_count=5 |
| 23 | Honest limitations in results.md / README.md | **WARN** | present=5/6, missing=['(f) portfolio demo / not for real lending'] |

## 2. Problems Found & Proposed Fixes
- **[LOW/MEDIUM (WARN)] Check #23 — Honest limitations in results.md / README.md:** present=5/6, missing=['(f) portfolio demo / not for real lending']
  - *Proposed Fix:* Add a one-sentence disclaimer at the top of `README.md` and `reports/results.md` explicitly noting that LendSense is a historical portfolio prototype and must not be used for real-world credit underwriting.

- **Informational Observations (Verified Honest Disclosures):**
  - Day 8 Optuna tuning yielded `+0.0004` ROC-AUC and `-0.0004` PR-AUC on untouched folds `3–4` (far smaller than `+0.0016` on tuning folds `0–2`); Day 8 report states this honestly.
  - Day 10 policy review cap (`15%`) was exceeded slightly on two held-out CV folds (`16.49%` on Fold 0, `15.77%` on Fold 2) due to discrete isotonic step shifts, though pooled held-out test review share naturally landed at `14.97%`.
  - Frozen isotonic calibration halved test equal-width ECE (`0.00459 -> 0.00238`) while costing `-0.0078` held-out test PR-AUC (`0.2945 -> 0.2867`) due to discrete step ties and left Decile 10 at `+1.07 pp` vs raw `+0.70 pp`.

## 3. What This Audit Cannot Prove
- This audit cannot prove that the held-out Home Credit test metrics generalize to external lenders, post-dataset macroeconomic regimes, or real-time production applicant streams.
- It cannot establish that the observed gender (`-7.72 pp` approval gap) and age (`28.24 pp` approval spread) differences or high proxy predictabilities (`0.8961` gender, `0.9620` under-30) satisfy any jurisdiction's legal or compliance requirements without dedicated legal/fair-lending review.
- It cannot validate the Day 10 cost weights (`C_FN=5, C_FP=1, C_REVIEW=0.5`) or the idealized `100%`-accurate manual review assumption against real portfolio loss-given-default and underwriter error distributions.

## 4. Go / No-Go for Phase 3 (GenAI Integration)
**Recommendation: GO (with minor documentation remediation).** Across all 23 adversarial checks, zero computational discrepancies (`< 1e-4` across CV/calibration/policy/test arithmetic; `< 1e-6` across independent pandas fairness recomputations), zero data or held-out leakage (permutation sanity ~`0.50`, strict 90/10 early stopping isolation, zero post-lock model/code edits, intact SHA-256 hashes, `50/50` pytest passing), and zero repository or `SK_ID_CURR` leaks were found; the predictive foundation (`models/xgb_final.json`, `calibrator_isotonic.joblib`, `policy_thresholds.json`, and `src/explain.py`) is sound for Phase 3 RAG/agent/API integration once the minor documentation portfolio disclaimer in Check #23 is added.

## 5. Generated Phase 2 Audit Deliverables & Figures
- `reports/phase2_audit.md` — this 23-check Phase 2 Gate report
- `reports/claims_ledger.md` — claims verification ledger and resume-safe wording
- `reports/60_phase2_cv_fold_roc_auc.png` — recomputed per-fold ROC-AUC across all 4 CV models
- `reports/61_phase2_train_cv_test_roc_auc.png` — Train (in-sample) vs. 5-fold CV vs. Held-Out Test ROC-AUC comparison
