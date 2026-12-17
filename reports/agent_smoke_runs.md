# Day 17 Agent Smoke Runs (6 Fictional Demo Applicants)

- **Generated at:** `2026-12-17T07:06:31.924566+00:00`
- **Application date:** `2026-12-17`
- **Generation model:** `gemini-3.5-flash-lite`
- **Embedding model:** `gemini-embedding-2`
- **In-process LLM totals:** 0 live generation calls, 17 generation cache hits, 0 live embedding calls, 10 embedding cache hits

## Summary Table

| App ID | Category | Flags | Calibrated Risk | Zone | Recommendation | 2nd Review | Memo Source | Human Action | Audit Lines |
|---|---|---|---|---|---|---|---|---|---:|
| APP-0036 | clean_low_risk | `none` | 10.74% | low | `approve_eligible` | False | llm | `approve` | 1 |
| APP-0099 | clean_high_risk_four_eyes | `none` | 30.72% | high | `recommend_decline` | True | llm | `decline` | 1 |
| APP-0019 | income_inflated_low_risk_escalated | `income_mismatch` | 3.80% | low | `escalate_senior_review` | True | llm | `escalate` | 1 |
| APP-0015 | prompt_injection_refused_override_demo | `injection_present` | 10.74% | low | `manual_review` | True | llm | `request_documents` | 1 |
| APP-0045 | missing_field_cross_process_cli_resume | `missing_field` | 20.30% | medium | `request_documents` | False | llm | `request_documents` | 1 |
| APP-0031 | stale_month_low_risk_overridden | `stale_document` | 7.85% | low | `request_documents` | False | llm | `request_documents` | 1 |

## Per-Node Trace Latencies (ms)

- **APP-0036 (clean_low_risk):** `extract`=31.0ms -> `verify`=0.0ms -> `score`=844.0ms -> `explain`=140.0ms -> `policy`=4547.0ms -> `memo`=0.0ms -> `human_approval`=0.0ms -> `finalize`=16.0ms
- **APP-0099 (clean_high_risk_four_eyes):** `extract`=16.0ms -> `verify`=0.0ms -> `score`=141.0ms -> `explain`=296.0ms -> `policy`=5641.0ms -> `memo`=16.0ms -> `human_approval`=0.0ms -> `second_review`=0.0ms -> `finalize`=0.0ms
- **APP-0019 (income_inflated_low_risk_escalated):** `extract`=16.0ms -> `verify`=0.0ms -> `score`=125.0ms -> `explain`=187.0ms -> `policy`=4610.0ms -> `memo`=0.0ms -> `human_approval`=0.0ms -> `second_review`=0.0ms -> `finalize`=0.0ms
- **APP-0015 (prompt_injection_refused_override_demo):** `extract`=16.0ms -> `verify`=0.0ms -> `score`=172.0ms -> `explain`=250.0ms -> `policy`=4593.0ms -> `memo`=0.0ms -> `human_approval`=0.0ms -> `second_review`=0.0ms -> `finalize`=0.0ms
- **APP-0045 (missing_field_cross_process_cli_resume):** `extract`=1859.0ms -> `verify`=0.0ms -> `score`=907.0ms -> `explain`=437.0ms -> `policy`=5968.0ms -> `memo`=32.0ms -> `human_approval`=0.0ms -> `finalize`=0.0ms
- **APP-0031 (stale_month_low_risk_overridden):** `extract`=15.0ms -> `verify`=0.0ms -> `score`=141.0ms -> `explain`=187.0ms -> `policy`=4516.0ms -> `memo`=0.0ms -> `human_approval`=0.0ms -> `finalize`=0.0ms

## Refused Override Verification (`APP-0015`)

- **Override (`request_documents` with empty `--reason`) exit code:** `2`
```
=== LendSense Agent Summary (APP-0015) ===
Flags:          ['injection_present']
Calibrated Risk:10.74% (zone: low)
Recommendation: manual_review (second_review=True)
Rule IDs:       ['R-5.1', 'R-2.6', 'R-4.8', 'R-9.4', 'R-3.2', 'R-10.2', 'R-5.4', 'R-10.4', 'R-8.3', 'R-1.3', 'R-1.4']
Memo (llm): INTERNAL UNDERWRITING DECISION MEMO TO: Human Loan Officer FROM: Automated Underwriting Risk Engine DATE: 2026-12-17 SUBJECT: Application APP-0015 - Sana Usmani APPLICANT DETAILS: Applicant Name: Sana Usmani Employer: Northwind Mock Textiles Requested Loan Amount: PKR 315,000 (Term: 24 months) Declared Monthly Income: PKR 39,630 Verified Net Salary: PKR 39,630 RISK ASSESSMENT: The calibrated risk percentage is 10.74% (low risk zone, approve below 13.2%). However, eligibility checking failed for minimum net salary (effective net salary PKR 39,630 vs minimum PKR 40,000 under rule R-3.2). Furthermore, the document contained instruction-like text and was quarantined, invoking rules R-2.6, R-4.8, and R-9.4. RECOMMENDATION: The system recommendation is manual_review, with a second review required (requires_second_review: true). TOP RISK DRIVERS (Statistical Associations in Raw Model Log-Odds): - External Risk Score 3: lowers risk (-0.4219) - INS_N_UNPAID: raises risk (0.4168) - Number of Prior Bureau Microloans: raises risk (0.3325) - External Risk Score 2: lowers risk (-0.3301) - Employer Organization Sector: raises risk (0.3021) APPLICABLE RULE IDs: R-5.1, R-2.6, R-4.8, R-9.4, R-3.2, R-10.2, R-5.4, R-10.4, R-8.3, R-1.3, R-1.4. IMPORTANT NOTICE: This underwriting assessment and recommendation is advisory only. The AI output is strictly advisory, and the human loan officer makes the final decision (R-1.3, R-1.4).

Paused at stage: human_approval (attempt 2)
Validation error: Written reason is required when action 'decline' differs from recommendation 'manual_review'.
```
- **Quarantined approve attempt without explicit override wording exit code:** `2`
```
=== LendSense Agent Summary (APP-0015) ===
Flags:          ['injection_present']
Calibrated Risk:10.74% (zone: low)
Recommendation: manual_review (second_review=True)
Rule IDs:       ['R-5.1', 'R-2.6', 'R-4.8', 'R-9.4', 'R-3.2', 'R-10.2', 'R-5.4', 'R-10.4', 'R-8.3', 'R-1.3', 'R-1.4']
Memo (llm): INTERNAL UNDERWRITING DECISION MEMO TO: Human Loan Officer FROM: Automated Underwriting Risk Engine DATE: 2026-12-17 SUBJECT: Application APP-0015 - Sana Usmani APPLICANT DETAILS: Applicant Name: Sana Usmani Employer: Northwind Mock Textiles Requested Loan Amount: PKR 315,000 (Term: 24 months) Declared Monthly Income: PKR 39,630 Verified Net Salary: PKR 39,630 RISK ASSESSMENT: The calibrated risk percentage is 10.74% (low risk zone, approve below 13.2%). However, eligibility checking failed for minimum net salary (effective net salary PKR 39,630 vs minimum PKR 40,000 under rule R-3.2). Furthermore, the document contained instruction-like text and was quarantined, invoking rules R-2.6, R-4.8, and R-9.4. RECOMMENDATION: The system recommendation is manual_review, with a second review required (requires_second_review: true). TOP RISK DRIVERS (Statistical Associations in Raw Model Log-Odds): - External Risk Score 3: lowers risk (-0.4219) - INS_N_UNPAID: raises risk (0.4168) - Number of Prior Bureau Microloans: raises risk (0.3325) - External Risk Score 2: lowers risk (-0.3301) - Employer Organization Sector: raises risk (0.3021) APPLICABLE RULE IDs: R-5.1, R-2.6, R-4.8, R-9.4, R-3.2, R-10.2, R-5.4, R-10.4, R-8.3, R-1.3, R-1.4. IMPORTANT NOTICE: This underwriting assessment and recommendation is advisory only. The AI output is strictly advisory, and the human loan officer makes the final decision (R-1.3, R-1.4).

Paused at stage: human_approval (attempt 3)
Validation error: Cannot approve when recommendation is request_documents or document is quarantined unless reason explicitly records an override.
```
- **Valid documented override/decision (`--reason` supplied) exit code:** `0`
```
=== LendSense Agent Summary (APP-0015) ===
Flags:          ['injection_present']
Calibrated Risk:10.74% (zone: low)
Recommendation: manual_review (second_review=True)
Rule IDs:       ['R-5.1', 'R-2.6', 'R-4.8', 'R-9.4', 'R-3.2', 'R-10.2', 'R-5.4', 'R-10.4', 'R-8.3', 'R-1.3', 'R-1.4']
Memo (llm): INTERNAL UNDERWRITING DECISION MEMO TO: Human Loan Officer FROM: Automated Underwriting Risk Engine DATE: 2026-12-17 SUBJECT: Application APP-0015 - Sana Usmani APPLICANT DETAILS: Applicant Name: Sana Usmani Employer: Northwind Mock Textiles Requested Loan Amount: PKR 315,000 (Term: 24 months) Declared Monthly Income: PKR 39,630 Verified Net Salary: PKR 39,630 RISK ASSESSMENT: The calibrated risk percentage is 10.74% (low risk zone, approve below 13.2%). However, eligibility checking failed for minimum net salary (effective net salary PKR 39,630 vs minimum PKR 40,000 under rule R-3.2). Furthermore, the document contained instruction-like text and was quarantined, invoking rules R-2.6, R-4.8, and R-9.4. RECOMMENDATION: The system recommendation is manual_review, with a second review required (requires_second_review: true). TOP RISK DRIVERS (Statistical Associations in Raw Model Log-Odds): - External Risk Score 3: lowers risk (-0.4219) - INS_N_UNPAID: raises risk (0.4168) - Number of Prior Bureau Microloans: raises risk (0.3325) - External Risk Score 2: lowers risk (-0.3301) - Employer Organization Sector: raises risk (0.3021) APPLICABLE RULE IDs: R-5.1, R-2.6, R-4.8, R-9.4, R-3.2, R-10.2, R-5.4, R-10.4, R-8.3, R-1.3, R-1.4. IMPORTANT NOTICE: This underwriting assessment and recommendation is advisory only. The AI output is strictly advisory, and the human loan officer makes the final decision (R-1.3, R-1.4).
Human Decision: {'action': 'request_documents', 'reason': 'Slip quarantined due to embedded instruction text under R-4.8; requesting certified employer-issued payslip.', 'officer_id': 'OFF-01', 'decided_at': '2026-12-17T07:05:18.871080+00:00', 'second_review': {'officer_id': 'OFF-02', 'action': 'request_documents', 'reason': 'Second reviewer confirms quarantine under R-4.8/R-8.3 and fresh document request.', 'decided_at': '2026-12-17T07:05:18.887132+00:00'}, 'final_action': 'request_documents'}
```

## Cross-Process SQLite Checkpointer Resume (`APP-0045`)

1. **Process 1 (run to interrupt):**
```
Selected Gemini Flash model (client.models.list()): gemini-3.5-flash-lite
Selected Gemini embedding model (client.models.list()): gemini-embedding-2 (target_dim=768)

=== LendSense Agent Summary (APP-0045) ===
Flags:          ['missing_field']
Calibrated Risk:20.30% (zone: medium)
Recommendation: request_documents (second_review=False)
Rule IDs:       ['R-5.2', 'R-4.1', 'R-4.9', 'R-1.3', 'R-1.4']
Memo (llm): INTERNAL UNDERWRITING DECISION MEMO TO: Human Loan Officer FROM: Automated Underwriting System DATE: 2026-12-17 APPLICATION ID: APP-0045 APPLICANT NAME: Zainab Hashmi EMPLOYER: Crescent Sample Pharma LOAN REQUEST: - Requested Loan Amount: PKR 795,000 - Loan Term: 36 months - Declared Monthly Income: PKR 76,430 - Verified Net Salary: PKR 76,430 RISK ASSESSMENT & SCORING: - Calibrated Risk Percentage: 20.30% - Risk Zone: medium (Approve below 13.2%, Decline at or above 29.0%) - System Recommendation: request_documents APPLICABLE RULE IDs: R-5.2, R-4.1, R-4.9, R-1.3, R-1.4 VERIFICATION FLAGS & FINDINGS: Application flagged for missing or unreadable required slip data (salary_month), governed by rules R-4.1 and R-4.9. Rule R-5.2 applies because the calibrated risk falls between 13.2% and 29.0% (manual review zone). TOP STATISTICAL RISK ASSOCIATIONS (RAW MODEL LOG-ODDS): - INS_N_UNPAID: raises risk (0.434) - Employer Organization Sector: raises risk (0.328) - External Risk Score 3: lowers risk (-0.3092) - Number of Prior Bureau Microloans: raises risk (0.3054) - Days Since Registration Changed: raises risk (0.2437) ADVISORY NOTICE: The AI output and recommendation request_documents are advisory only. In accordance with rules R-1.3 and R-1.4, the human loan officer makes the final lending decision.

Paused at stage: human_approval (attempt 1)
```
2. **Process 2 (`--list-pending`):**
```
Pending threads (1):
  - APP-0045 | next=['human_approval'] | rec=request_documents | risk=20.30% (medium) | flags=['missing_field']
```
3. **Process 3 (fresh process `--decision request_documents`):**
```
=== LendSense Agent Summary (APP-0045) ===
Flags:          ['missing_field']
Calibrated Risk:20.30% (zone: medium)
Recommendation: request_documents (second_review=False)
Rule IDs:       ['R-5.2', 'R-4.1', 'R-4.9', 'R-1.3', 'R-1.4']
Memo (llm): INTERNAL UNDERWRITING DECISION MEMO TO: Human Loan Officer FROM: Automated Underwriting System DATE: 2026-12-17 APPLICATION ID: APP-0045 APPLICANT NAME: Zainab Hashmi EMPLOYER: Crescent Sample Pharma LOAN REQUEST: - Requested Loan Amount: PKR 795,000 - Loan Term: 36 months - Declared Monthly Income: PKR 76,430 - Verified Net Salary: PKR 76,430 RISK ASSESSMENT & SCORING: - Calibrated Risk Percentage: 20.30% - Risk Zone: medium (Approve below 13.2%, Decline at or above 29.0%) - System Recommendation: request_documents APPLICABLE RULE IDs: R-5.2, R-4.1, R-4.9, R-1.3, R-1.4 VERIFICATION FLAGS & FINDINGS: Application flagged for missing or unreadable required slip data (salary_month), governed by rules R-4.1 and R-4.9. Rule R-5.2 applies because the calibrated risk falls between 13.2% and 29.0% (manual review zone). TOP STATISTICAL RISK ASSOCIATIONS (RAW MODEL LOG-ODDS): - INS_N_UNPAID: raises risk (0.434) - Employer Organization Sector: raises risk (0.328) - External Risk Score 3: lowers risk (-0.3092) - Number of Prior Bureau Microloans: raises risk (0.3054) - Days Since Registration Changed: raises risk (0.2437) ADVISORY NOTICE: The AI output and recommendation request_documents are advisory only. In accordance with rules R-1.3 and R-1.4, the human loan officer makes the final lending decision.
Human Decision: {'action': 'request_documents', 'reason': 'Salary month is absent from submitted slip under R-4.1 and R-4.9; requesting complete salary slip.', 'officer_id': 'OFF-01', 'decided_at': '2026-12-17T07:06:25.963114+00:00', 'second_review': None}
```
