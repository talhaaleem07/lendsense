# LendSense Demo Video Script (`3:00` + `0:30` Versions)

---

## Pre-Recording Checklist

- **Warm up the Render API** ~2 minutes before recording by opening `https://lendsense.onrender.com/health` in a separate tab until it returns `{"status":"ok",...}`.
- **Account:** Log in with your demo officer/senior-officer accounts (available on request at `talhaaleem07@gmail.com`). Never show `.env`, Render/Vercel dashboards, API keys, or tokens on screen.
- **Browser Setup:** Use a clean browser profile at `110%` zoom, hide bookmarks bar, close personal tabs, and enable Windows Do Not Disturb / Focus Assist.
- **Recording:** `1080p` (`1920x1080`) using Windows Game Bar (`Win+G`) or OBS. Run a 10-second mic test first; plan two takes.
- **If the Server Is Cold:** Say calmly: *"The backend runs on Render's free tier, which sleeps after 15 minutes of inactivity—our BFF shows this ServerWaking recovery screen and automatically retries for up to 150 seconds."*
- **Where to Upload:** Upload to **YouTube (Unlisted)** and pin it in **LinkedIn Featured** + link it from your portfolio/application messages.

---

## Exact Click Path (Fictional Sample Applicants)

1. `/login`: Sign in as `officer` (demo account).
2. `/applications/new`: Select sample **`APP-0036`** -> Create application -> Upload **`slip_036.pdf`** -> Click **Run assistant**.
3. `Review` tab: Walk through Risk (`10.74%`), Verification table, Top-5 Factors, click **`R-5.1`** citation dialog, Memo -> Click **Approve** -> `Audit` tab.
4. Log out -> Sign in as `senior_officer` -> Open **`APP-0015`** (or create `APP-0015` + upload `slip_015.pdf` beforehand) -> Show **quarantined injection** -> Try **Approve** without reason (refused) -> Submit **Request documents** with reason -> Show **four-eyes** requirement -> Switch to second `senior_officer` (`SEN-02`) to complete.
5. Log out -> Sign in as `admin` -> `/admin` -> Click **Verify audit chain**, **Refresh metrics**, and **Refresh drift**.

---

## 3:00 Time-Coded Script

| Time | Shot / Screen | Narration |
|---|---|---|
| **0:00 – 0:15** | Title slide / `/applications` queue | "LendSense is an AI-assisted credit-risk underwriting prototype that pairs calibrated XGBoost scoring with bounded Gemini document extraction—while keeping human officers in control." |
| **0:15 – 1:00** | `APP-0036`: Upload `slip_036.pdf` -> Run assistant -> `Review` tab | "On a clean fictional case, the officer uploads a synthetic salary slip and triggers asynchronous scoring. LangGraph extracts fields, verifies arithmetic and freshness deterministically, and scores risk at `10.74%`—computed strictly by the frozen XGBoost and isotonic model, never the LLM. Below are the Top-5 TreeSHAP drivers—explicitly labeled as associations, not causes—clickable policy rules from pgvector RAG, and an advisory draft memo. Approving logs the decision cleanly." |
| **1:00 – 1:45** | `APP-0015` (`slip_015.pdf`): Quarantine, refusal, four-eyes | "Now look at an adversarial prompt-injection slip. The deterministic scanner quarantines the document without displaying injected text, blocks auto-approval, and requires a senior officer. Trying to approve without a written override reason is refused by the FastAPI backend. Submitting `Request documents` moves the case to `awaiting_second_review`, where a **different** senior officer must complete the four-eyes check." |
| **1:45 – 2:15** | `Audit` tab -> `/admin` (Verify audit chain + Monitoring) | "Every action—from upload to refusal to second review—is recorded in an append-only, SHA-256 hash-chained `audit_log`. In the Admin view, an administrator (who can never decide cases) can verify the hash chain, inspect per-process latency percentiles, and check Population Stability Index drift—honestly flagging `alert` on demo traffic because demo applicants supply only ~13 of 205 model features." |
| **2:15 – 2:45** | Architecture / Key Results slide or README | "Under the hood: `261,384` training rows and a single locked evaluation on `46,127` held-out rows (`0.7897` ROC-AUC), isotonic calibration, cost-based 3-zone policy, a fairness and proxy audit, `20/20` adversarial safety invariants, and a six-job GitHub Actions pipeline—deployed on Vercel, Render, and Neon free tiers." |
| **2:45 – 3:00** | Closing screen (`github.com/talhaaleem07/lendsense`) | "Every limitation—from synthetic PDFs to partial demo inputs—is documented in the model card and repository. Thanks for watching." |

---

## 0:30 Elevator Version

- **0:00 – 0:10:** "LendSense is a credit-risk underwriting assistant combining calibrated XGBoost (`0.7897` held-out ROC-AUC) with Gemini document extraction and LangGraph human-in-the-loop controls."
- **0:10 – 0:22:** "The LLM never touches the risk score or approves loans—it extracts synthetic slips and drafts memos while deterministic rules, four-eyes RBAC, and a SHA-256 hash-chained audit log enforce policy."
- **0:22 – 0:30:** "Deployed across Vercel Next.js BFF, Render FastAPI, and Neon pgvector Postgres with full CI/CD and drift monitoring."
