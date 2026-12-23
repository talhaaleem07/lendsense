# Security Policy

## Scope

LendSense is an open-source portfolio demonstration of a credit-risk decision-support system. The live demo and repository operate exclusively on **fictional applicants, synthetic salary slips, and a fictional lending policy (`v1.1`)**. No real borrower Personally Identifiable Information (PII), live KYC/credit-bureau feeds, or production financial transactions are processed or stored.

## Reporting a Vulnerability

If you discover a security issue in the codebase, Next.js BFF, FastAPI service, or live demo deployment, please report it privately before disclosing it publicly:

- **Email:** `talhaaleem07@gmail.com`
- **Subject:** `[LendSense Security] <short summary>`
- **Please include:** steps to reproduce, affected endpoint or file, and impact assessment.

Reports are reviewed on a best-effort basis for this portfolio project.

## Out of Scope

- Intentional demo-mode limitations (for example, `DEMO_MODE=true` rejecting non-synthetic PDFs or daily LLM quota limits).
- Prompt-injection test payloads inside `demo/adversarial_slips/` (these are intentional security test fixtures).
- Automated vulnerability scanners or high-volume load/flooding against the free-tier demo deployment (`https://lendsense.vercel.app` / `https://lendsense.onrender.com`).
- Theoretical attacks requiring access to private GitHub Release model artifacts or environment secrets not present in the public repository.
