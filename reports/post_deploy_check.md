# LendSense Post-Deploy Verification Report

- **Initial /health warmth classification:** `warm`

| Step | HTTP Status | Latency (ms) | Note |
|---|---:|---:|---|
| API GET /health | 200 | 432.3 | warm, status=ok |
| API direct /applications (no gateway key) | 401 | 0.0 | gateway_required enforced |
| API /docs & /openapi.json disabled | 403 | 0.0 | not served publicly |
| Web GET /login | 200 | 1848.8 | CSP nonce + headers OK |
| Web POST /api/auth/login | 200 | 1263.0 | role=officer |
| Web GET /api/auth/me | 200 | 944.8 | no-store OK |
| POST /api/bff/applications | 201 | 284.3 | APP-414E1F1E |
| POST .../documents | 201 | 242.7 | v1 uploaded |
| POST .../score?wait=false | 202 | 197.4 | queued |
| Poll #1 | 200 | 232.8 | status=scoring |
| Poll #2 | 200 | 201.5 | status=scoring |
| Poll #3 | 200 | 276.5 | status=scoring |
| Poll #4 | 200 | 201.7 | status=scoring |
| Poll #5 | 200 | 233.0 | status=scoring |
| Poll #6 | 200 | 203.3 | status=scoring |
| Poll #7 | 200 | 226.9 | status=scoring |
| Poll #8 | 200 | 250.1 | status=scoring |
| Poll #9 | 200 | 191.2 | status=scoring |
| Poll #10 | 200 | 231.2 | status=scoring |
| Poll #11 | 200 | 214.5 | status=scoring |
| Poll #12 | 200 | 203.5 | status=pending_review |
| GET .../review | 200 | 199.9 | risk=10.74% |
| POST /api/auth/logout + replay | 401 | 0.0 | cookie invalidated (401) |
| Login flood check (6 attempts) | 429 | 0.0 | 429 rate-limited |
