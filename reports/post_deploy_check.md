# LendSense Post-Deploy Verification Report

- **Initial /health warmth classification:** `warm`

| Step | HTTP Status | Latency (ms) | Note |
|---|---:|---:|---|
| API GET /health | 200 | 351.6 | warm, status=ok |
| API direct /applications (no gateway key) | 403 | 0.0 | gateway_required enforced |
| API /docs & /openapi.json disabled | 403 | 0.0 | not served publicly |
| Web GET /login | 200 | 1783.7 | CSP nonce + headers OK |
| Web POST /api/auth/login | 200 | 1222.0 | role=officer |
| Web GET /api/auth/me | 200 | 435.6 | no-store OK |
| POST /api/bff/applications | 201 | 308.1 | APP-D3AF91AB |
| POST .../documents | 201 | 517.8 | v1 uploaded |
| POST .../score?wait=false | 202 | 242.4 | queued |
| Poll #1 | 200 | 1351.4 | status=scoring |
| Poll #2 | 200 | 1238.3 | status=scoring |
| Poll #3 | 200 | 616.0 | status=scoring |
| Poll #4 | 200 | 1076.4 | status=scoring |
| Poll #5 | 200 | 1072.4 | status=scoring |
| Poll #6 | 200 | 683.4 | status=scoring |
| Poll #7 | 200 | 2407.0 | status=pending_review |
| GET .../review | 200 | 3483.8 | risk=10.74% |
| POST /api/auth/logout + replay | 401 | 0.0 | cookie invalidated (401) |
| Login flood check (6 attempts) | 429 | 0.0 | 429 rate-limited |
