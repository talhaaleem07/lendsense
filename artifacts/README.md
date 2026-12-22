# LendSense Deployable Inference Artifacts (`artifacts/`)

This directory holds byte-identical copies of the five frozen inference files required by the FastAPI underwriting service when `MODEL_DIR=/app/artifacts` (for example in Docker / Render deployment):

| File | Purpose | Size |
|---|---|---|
| `xgb_final.json` | Frozen tuned XGBoost booster (205 features) | `4,674,798` B (`~4.5 MiB`) |
| `final_model_meta.json` | Feature names, training date, and model metadata | `12,434` B |
| `calibrator_isotonic.joblib` | Fitted isotonic probability calibrator | `3,447` B |
| `policy_thresholds.json` | Calibrated zone cutoffs (`t_low=0.132`, `t_high=0.290`) | `1,081` B |
| `categories.json` | Categorical vocabularies for `apply_categories` | `2,975` B |
| `manifest.json` | SHA-256 digests (sourced from `models/frozen_hashes.json`) and version labels | — |

## Privacy & Competition Rules Notice

- **No applicant rows:** None of these files contain training rows, applicant PII, or Home Credit records (`categories.json` holds only categorical level names, and `final_model_meta.json` holds schema/aggregate stats).
- **Commit decision belongs to the repository owner:** `models/` is git-ignored locally. Before pushing `artifacts/` to a public or competition-affiliated remote repository, confirm whether committing trained model weights (`xgb_final.json`, ~4.7 MB) complies with the dataset/competition terms. In GitHub Actions CI, the `docker` job automatically skips if `artifacts/manifest.json` is not committed.
