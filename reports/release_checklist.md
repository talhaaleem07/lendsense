# LendSense v1.0.0 Release Checklist

Manual release checklist for the repository owner. Do **not** run migrations or deployments automatically; execute these steps in order after reviewing `git status` and `git diff`.

---

## 1. Pre-Merge & Hygiene Gate
- [ ] Review `git status --porcelain` and `git diff --stat` (confirm `docs/`, `reports/final_facts.md`, `reports/release_checklist.md`, `CHANGELOG.md`, `README.md`, and `node_modules/` untracking).
- [ ] Confirm offline suites green: `.\.venv\Scripts\ruff.exe check api tests`, `.\.venv\Scripts\python.exe -m pytest tests/ -q`, `cd web && npm run lint && npm run typecheck && npm test && npm run build`, `python scripts/ci_hygiene.py`.
- [ ] Commit release-prep changes to `main` (or merge PR into `main`) and push to GitHub.

---

## 2. Database Backup & Additive Migrations (Neon Postgres `app` Schema)
1. **Create a Neon branch/backup** of the live database before running migrations.
2. **Apply migrations `003`–`006`** (exact command):
   ```powershell
   .\.venv\Scripts\python.exe -m api.manage migrate
   ```
3. **Backfill officer emails** for existing accounts (`officer1`, `officer2`, `senior1`, `senior2`, `admin1`) before deploying the email-auth API:
   ```powershell
   .\.venv\Scripts\python.exe -m api.manage set-officer-email --officer-id <ID> --email <EMAIL>
   ```
   *(Repeat for all 5 existing accounts; check IDs with `python -m api.manage list-officers`.)*

---

## 3. Environment & Deploy Order (Render API -> Vercel Web)
1. **Render API (`lendsense`):** Verify required env vars (`DATABASE_URL`, `JWT_SECRET`, `API_GATEWAY_KEY`, `GEMINI_API_KEY`, `ARTIFACTS_GITHUB_TOKEN`, `DEPLOYMENT_MODE=demo`, `CORS_ORIGINS=https://lendsense.vercel.app`, `WEB_BASE_URL=https://lendsense.vercel.app`).
2. **Deploy Render API first** and wait for `/health` -> `200` (`status: ok`).
3. **Vercel Web (`web/` root):** Verify `API_BASE_URL=https://lendsense.onrender.com`, `API_GATEWAY_KEY`, and deploy `web/`.

---

## 4. Post-Deploy Verification (Strict Gateway Check)
```powershell
$env:WEB_URL="https://lendsense.vercel.app"
$env:API_URL="https://lendsense.onrender.com"
$env:CHECK_EMAIL="<DEMO_OFFICER_EMAIL>"
$env:CHECK_PASSWORD="<DEMO_OFFICER_PASSWORD>"
$env:CHECK_MODE="demo"
.\.venv\Scripts\python.exe scripts/post_deploy_check.py
```
- Confirm direct API call without `X-Gateway-Key` returns strict `403` with `code: gateway_required`.
- Confirm `/api/bff/config` returns `deployment_mode: demo`, `samples_enabled: true`.
- Smoke-check `/login` (email sign-in, Light/Dark/System toggle), `/applications`, `/applications/new` (4-step wizard), `/applications/[id]` (Document, Review, Audit), and `/admin` (Overview, Monitoring, Users).

---

## 5. GitHub Release (`v1.0.0`) & Repository Settings
- **Tag & Release:**
  ```bash
  git tag -a v1.0.0 -m "LendSense v1.0.0 — Calibrated Credit Underwriting & Human-in-the-Loop Portal"
  git push origin v1.0.0
  ```
- **GitHub Release Notes:** Summarize `CHANGELOG.md` `[1.0.0]` highlights (leak-free XGBoost + Isotonic + TreeSHAP, Gemini extraction + pgvector/TF-IDF RAG, LangGraph four-eyes human approval, Next.js BFF + FastAPI + Postgres portal, and P1–P7 security/UI upgrades).
- **Repository Settings:**
  - **Description:** `End-to-end credit-risk underwriting prototype: calibrated XGBoost, TreeSHAP, bounded Gemini RAG/extraction, LangGraph four-eyes review, and Next.js + FastAPI portal.`
  - **Website:** `https://lendsense.vercel.app`
  - **Topics:** `credit-risk`, `xgboost`, `shap`, `langgraph`, `fastapi`, `nextjs`, `pgvector`, `human-in-the-loop`, `explainable-ai`
  - **Social Preview Image:** Use `reports/ui/05_review_risk_and_factors.png` (or a `1280x640` crop showing the calibrated risk bar + Top-5 SHAP drivers).

---

## 6. Rollback Plan
- **Web regression:** Promote previous Vercel deployment in Vercel Dashboard -> Deployments -> Instant Rollback.
- **API regression:** Roll back Render service to previous commit/deploy; migrations `003`–`006` are additive (`username` retained nullable), or restore the pre-migration Neon branch if needed.
