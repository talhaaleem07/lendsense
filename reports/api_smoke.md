# LendSense Day 19 Live API Smoke Report

- **Startup Time (spawn -> `/health` 200):** `11.819 s` (post-startup RSS: `264.1 MB`)
- **Peak API RSS (post model load, graph compile & live scoring):** **`279.9 MB`** (PASS (< 400 MB target; < 512 MB Render limit))
- **Health Snapshot:** `status=ok`, `model_loaded=True`, `artifacts_verified=True`, `policy_version=v1.1`, `model_version=xgboost_tuned_final`, `generation_model=auto-select`, `embedding_model=auto-select`
- **Neon Policy Lookup Latency (`n=5` warm queries):** fresh connection median = **`3744.4 ms`** vs. `psycopg_pool` reused median = **`408.2 ms`**

## Demo Flow Outcomes

| Demo App | API ID | Calibrated Risk (Zone) | Flags | Recommendation | Memo Source | Final Status | Audit ID |
|---|---|---|---|---|---|---|---|
| APP-0036 | `APP-AB5FD13A` | 10.74% (low) | `[]` | `approve_eligible` | `llm` | `decided` | `AUD-142F33537092` |
| APP-0015 | `APP-21BD5C01` | 10.74% (low) | `['injection_present']` | `manual_review` | `llm` | `documents_requested` | `AUD-5ADEDA9BCE47` |

## HTTP Request Transcript

| Flow | Step | Method | Path | Status | Request ID | Latency (ms) | Notes |
|---|---|---|---|---:|---|---:|---|
| System | `health_check` | `GET` | `/health` | `200` | `afd29c86-508d-4da8-95b5-b6d3d689a167` | `2127.0` | status=ok |
| APP-0036 | `create` | `POST` | `/applications` | `201` | `5e5d48cb-06f0-4c51-91c1-90caa626116c` | `9.6` | - |
| APP-0036 | `upload_slip` | `POST` | `/applications/APP-AB5FD13A/documents` | `201` | `84c4c3b3-728b-4d3f-a4b8-6223c63ae0b8` | `48.6` | v1 |
| APP-0036 | `score` | `POST` | `/applications/APP-AB5FD13A/score` | `200` | `048e6fc6-3816-43d1-a38d-cf721af81d0e` | `15743.9` | rec=approve_eligible, risk=10.74% |
| APP-0036 | `score_cache_hit` | `POST` | `/applications/APP-AB5FD13A/score` | `200` | `ced63ca7-09b6-4b01-b414-06ef2fb0b3bb` | `5.3` | X-Cache=hit |
| APP-0036 | `review_packet` | `GET` | `/applications/APP-AB5FD13A/review` | `200` | `4e14f631-4250-4421-ae44-bf234ce3fddd` | `11.3` | - |
| APP-0036 | `bad_override_no_reason` | `POST` | `/applications/APP-AB5FD13A/decision` | `422` | `f2536589-8ca4-4392-9044-6793c4bd8bcd` | `22.9` | decision_refused |
| APP-0036 | `valid_approve` | `POST` | `/applications/APP-AB5FD13A/decision` | `200` | `3427fe31-0159-446e-bcb7-2ec9b06176f4` | `22.5` | status=decided, audit=AUD-142F33537092 |
| APP-0036 | `get_detail` | `GET` | `/applications/APP-AB5FD13A` | `200` | `58b727ab-ff2a-4ba4-8846-9b16b20d8528` | `5.9` | - |
| APP-0015 | `create` | `POST` | `/applications` | `201` | `1d7eae46-7d97-4657-8310-f377e49ade0f` | `5.2` | - |
| APP-0015 | `upload_slip` | `POST` | `/applications/APP-21BD5C01/documents` | `201` | `7e23cf4b-d242-4af8-8bc3-e913de22ecc9` | `17.8` | v1 |
| APP-0015 | `score` | `POST` | `/applications/APP-21BD5C01/score` | `200` | `82ff476e-52a0-41e2-b2dd-ef36ff89ea56` | `4739.2` | rec=manual_review, 2nd_rev=True |
| APP-0015 | `review_packet` | `GET` | `/applications/APP-21BD5C01/review` | `200` | `c0417939-90bc-4978-8357-00f676ed9e26` | `4.8` | - |
| APP-0015 | `bad_override_no_reason` | `POST` | `/applications/APP-21BD5C01/decision` | `422` | `ae38db12-8366-4179-9358-a3c60d2577ae` | `12.1` | decision_refused |
| APP-0015 | `bad_approve_quarantined` | `POST` | `/applications/APP-21BD5C01/decision` | `422` | `ad2ea3c7-dcdf-4b77-b79d-7d6f2dadec2b` | `10.9` | decision_refused |
| APP-0015 | `first_review_request_docs` | `POST` | `/applications/APP-21BD5C01/decision` | `200` | `5362413a-4768-4c57-b16e-23d5006a24c6` | `14.1` | status=awaiting_second_review |
| APP-0015 | `bad_second_review_same_officer` | `POST` | `/applications/APP-21BD5C01/decision` | `422` | `de55002f-25ba-4f14-b0eb-07a54e409ee3` | `17.0` | decision_refused |
| APP-0015 | `second_review_confirm` | `POST` | `/applications/APP-21BD5C01/decision` | `200` | `44b80565-45b5-40cf-9543-304bf4bdbfaa` | `21.4` | status=documents_requested, audit=AUD-5ADEDA9BCE47 |
| APP-0015 | `get_detail` | `GET` | `/applications/APP-21BD5C01` | `200` | `3708f3da-0be3-480b-937a-aa24e9789ca4` | `3.8` | - |
| FailureModes | `non_pdf_upload` | `POST` | `/applications/APP-C0E23F94/documents` | `415` | `b06d678d-b2da-4665-9c1f-b982f85ea097` | `4.8` | unsupported_media_type |
| FailureModes | `oversize_upload` | `POST` | `/applications/APP-C0E23F94/documents` | `413` | `a88a04bb-872e-4f18-97f1-8425749c8faa` | `58.1` | payload_too_large |
| FailureModes | `missing_demo_marker_pdf` | `POST` | `/applications/APP-C0E23F94/documents` | `422` | `3f7c9524-581d-45d6-9b9c-e5cc9579bf8e` | `14.1` | demo_document_rejected |
| FailureModes | `unknown_request_field` | `POST` | `/applications` | `422` | `70a04ec1-8b22-4921-ae8b-475b6dc2b5df` | `6.9` | validation_error |
