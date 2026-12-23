# LendSense UI Screenshots (`reports/ui/`)

Captured via `cd web && npm run shots` (`web/e2e/readme-shots.spec.ts`) on Microsoft Edge against a temporary Neon Postgres schema (`test_*`), using strictly fictional demo applicants and slips with password inputs masked.

| File | Description |
|---|---|
| `01_login.png` | Officer & admin sign-in screen (`/login`, `1440x900`) |
| `02_list.png` | Application queue table with status, risk zone, and recommendation badges (`/applications`, `1440x900`) |
| `03_new_application.png` | New application intake form loaded with fictional sample `APP-0036` (`/applications/new`) |
| `04_document_upload.png` | Document & Scoring tab after uploading synthetic `slip_036.pdf` |
| `05_review_risk_and_factors.png` | Recommendation card, SVG calibrated risk bar (`13.2%` / `29.0%` bands), and Top-5 SHAP factor bars |
| `06_review_verification_and_citations.png` | Deterministic verification table and separated policy citation groups |
| `07_rule_dialog.png` | Accessible policy rule detail dialog (`GET /policy/rules/{rule_id}`) |
| `08_memo_and_decision.png` | Advisory draft memo (`AI draft` / `Template`) and officer decision panel |
| `09_refusal_message.png` | Inline backend refusal (`422 decision_refused`) when overriding without a written reason |
| `10_second_review.png` | Four-eyes `awaiting_second_review` panel with First Review Summary (`APP-0015`) |
| `11_audit_timeline.png` | Vertical hash-chained audit timeline in `Asia/Karachi` time (`Audit` tab) |
| `12_admin_verify.png` | Admin tamper-evident audit-chain verification card (`/admin`) |
| `13_admin_monitoring.png` | Admin per-process latency percentiles table and PSI drift table with demo caveat (`/admin`) |
| `14_mobile_list.png` | Responsive `390x844` mobile card view of `/applications` |
| `15_mobile_review.png` | Responsive `390x844` mobile view of `/applications/[id]` Review tab |
