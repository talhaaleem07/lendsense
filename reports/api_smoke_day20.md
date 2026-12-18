# LendSense Day 20 Live API Smoke Report

- **Temp Schema Used (dropped after run):** `smoke_a14cf55814` (`REPOSITORY_BACKEND=postgres`, `CHECKPOINT_BACKEND=postgres`, `DOCS_ENABLED=false`)
- **Startup Time (boot #1 -> `/health` 200):** `20.166 s` (`266.0 MB` RSS); **Boot #2 (crash-restart):** `17.632 s` (`267.4 MB` RSS)
- **Peak API RSS:** **`281.5 MB`** (PASS (< 400 MB target; < 512 MB Render limit))
- **Audit Tamper Detection:** clean chain `OK (41 audit entries verified)` -> tampered `seq=2` detected (`broken_seq=2`, `hash mismatch at seq=2: entry was modified`)

## Demo Flow Outcomes

| Demo App | API ID | Calibrated Risk (Zone) | Recommendation | Final Status | Audit ID |
|---|---|---|---|---|---|
| APP-0036 | `APP-785E11A2` | 10.74% (low) | `approve_eligible` | `decided` | `AUD-E97F6FD43950` |
| APP-0015 | `APP-9C50988C` | 10.74% (low) | `manual_review` | `documents_requested` | `AUD-51F34AA268B9` |

## HTTP Request Transcript

| Flow | Step | Method | Path | Status | Request ID | Latency (ms) | Notes |
|---|---|---|---|---:|---|---:|---|
| System | `health_check_boot1` | `GET` | `/health` | `200` | `fdfd91f8-9a34-4d16-8acb-f82f274d385d` | `0.0` | status=ok, startup=20.166s, rss=266.0MB |
| Security | `docs_disabled` | `GET` | `/docs` | `404` | `a8d616df-1a96-4f95-b1bb-12e0b8028fda` | `0.0` | - |
| AuthFailures | `no_token` | `GET` | `/applications` | `401` | `abc40a60-c09b-4ca9-b797-883687489c54` | `635.3` | - |
| AuthFailures | `forged_token` | `GET` | `/auth/me` | `401` | `995996c9-83a5-4e96-a6c7-fb3bb889ed37` | `781.4` | - |
| AuthFailures | `alg_none_token` | `GET` | `/auth/me` | `401` | `0084224f-b692-409b-a01e-417906fb19dd` | `710.5` | - |
| AuthFailures | `expired_token` | `GET` | `/auth/me` | `401` | `7243a6ee-cbe8-4c3b-b346-58a353715ee0` | `628.1` | - |
| RBAC | `admin_denied_create_app` | `POST` | `/applications` | `403` | `4c5a556d-0110-4d90-8a74-fe0b0ac4a4ce` | `809.2` | - |
| RBAC | `officer_denied_admin_audit` | `GET` | `/admin/audit/verify` | `403` | `70fe1d23-b111-4da1-ab51-3c7f973c3acb` | `1419.8` | - |
| APP-0036 | `create` | `POST` | `/applications` | `201` | `8a7604a3-f359-42de-a66b-bae4c3c139c6` | `2133.6` | - |
| APP-0036 | `upload_slip` | `POST` | `/applications/APP-785E11A2/documents` | `201` | `68e9f803-b0d9-4fff-854e-5598ab3740b9` | `4159.6` | - |
| APP-0036 | `score` | `POST` | `/applications/APP-785E11A2/score` | `200` | `8f8165fb-4cfd-47b0-9d51-09164f5b81e4` | `18514.2` | rec=approve_eligible, risk=10.74% |
| APP-0036 | `review_packet` | `GET` | `/applications/APP-785E11A2/review` | `200` | `500ccc77-f0a7-4d75-9422-25525ae4f238` | `4374.9` | - |
| APP-0036 | `refused_override_no_reason` | `POST` | `/applications/APP-785E11A2/decision` | `422` | `8a457a39-9731-4897-9e9e-348364508d8d` | `4691.4` | - |
| APP-0036 | `valid_approve` | `POST` | `/applications/APP-785E11A2/decision` | `200` | `793260e6-40b8-44b7-b4bd-e9562703e0da` | `8723.2` | audit=AUD-E97F6FD43950 |
| APP-0036 | `get_app_audit` | `GET` | `/applications/APP-785E11A2/audit` | `200` | `57cfd493-9ff8-4373-944f-bb096b84b887` | `3831.4` | events=5 |
| APP-0015 | `create` | `POST` | `/applications` | `201` | `2c38d6f3-7a79-42bf-be89-5a91549e245a` | `2408.9` | - |
| APP-0015 | `upload_slip` | `POST` | `/applications/APP-9C50988C/documents` | `201` | `961e6e47-6d19-4231-b2b7-3583ac661fed` | `5237.5` | - |
| APP-0015 | `score_before_restart` | `POST` | `/applications/APP-9C50988C/score` | `200` | `09fac77b-36cb-4426-b0a8-ee74333cab7b` | `14187.6` | rec=manual_review, 2nd_rev=True |
| Durability | `restart_health_boot2` | `GET` | `/health` | `200` | `b5e041ee-47ed-4772-9dbb-47e216f0984b` | `0.0` | startup=17.632s, rss=267.4MB |
| Durability | `get_app_after_restart` | `GET` | `/applications/APP-9C50988C` | `200` | `159bf7f3-912b-4311-8f80-a0fefb60d666` | `3443.4` | status=pending_review |
| Durability | `get_review_after_restart` | `GET` | `/applications/APP-9C50988C/review` | `200` | `4bc24ccd-1009-4ed5-8009-ec23ef1d1b0a` | `2773.4` | pending=human_approval |
| APP-0015 | `refused_override_no_reason` | `POST` | `/applications/APP-9C50988C/decision` | `422` | `a766c863-76b5-4095-b1d8-f1ef7787dbf6` | `7124.1` | - |
| APP-0015 | `refused_quarantined_approve` | `POST` | `/applications/APP-9C50988C/decision` | `422` | `5b00248d-f638-4664-97b8-6a2632b49803` | `5051.6` | - |
| APP-0015 | `first_decision_senior1` | `POST` | `/applications/APP-9C50988C/decision` | `200` | `b8093351-d5af-40c7-ada8-b4ba29d0551a` | `8342.9` | status=awaiting_second_review |
| APP-0015 | `refused_wrong_role_second_review` | `POST` | `/applications/APP-9C50988C/decision` | `403` | `13a62db1-2593-44a5-8094-b75ed8a40329` | `2103.1` | - |
| APP-0015 | `refused_same_officer_twice` | `POST` | `/applications/APP-9C50988C/decision` | `422` | `ec705573-58f8-4814-a83b-ab3da754bcad` | `5252.4` | - |
| APP-0015 | `second_decision_senior2` | `POST` | `/applications/APP-9C50988C/decision` | `200` | `8d041d12-ab5a-40d8-8589-9e9fa4022255` | `13900.8` | status=documents_requested, audit=AUD-51F34AA268B9 |
| FailureModes | `missing_demo_marker` | `POST` | `/applications/APP-ABD18CC5/documents` | `422` | `e8e6d0cf-4918-45ca-85dc-04bd1b1c4d4d` | `2481.3` | - |
| RateLimits | `score_per_officer_flood_429` | `POST` | `/applications/APP-ABD18CC5/score` | `429` | `41ec8c14-23e6-44bf-aff5-a938748539cc` | `1731.3` | Retry-After=6 |
| AuthFailures | `logout_revoke` | `POST` | `/auth/logout` | `200` | `5f8251ee-3df5-430b-bd2d-a37711916726` | `2393.1` | - |
| AuthFailures | `revoked_token_rejected` | `GET` | `/auth/me` | `401` | `639deefb-d2e1-4051-b859-1e75d6cace5f` | `1980.5` | - |
| AuthFailures | `wrong_password` | `POST` | `/auth/login` | `401` | `b80f6d00-6518-4efa-beb1-492e78a0c794` | `3732.6` | - |
| RateLimits | `login_flood_429` | `POST` | `/auth/login` | `429` | `60787163-29a8-49c9-90c4-d8c087039820` | `642.1` | Retry-After=46 |
| Audit | `verify_audit_clean` | `GET` | `/admin/audit/verify` | `200` | `1f89419c-bb93-4867-b2dc-c799a1ec6069` | `5040.8` | OK (41 audit entries verified) |
| Audit | `verify_audit_tampered` | `GET` | `/admin/audit/verify` | `200` | `824d0788-ca10-4ab9-8577-c99397edf4d4` | `1537.4` | valid=False, broken_seq=2 |
| AuthFailures | `db_lockout_blocks_valid_password` | `POST` | `/auth/login` | `429` | `b17c5545-c811-4630-81ed-9da974939b6d` | `1847.0` | Retry-After=868 |
