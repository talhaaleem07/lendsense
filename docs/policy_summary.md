# Day 15: Fictional Lending Policy & pgvector Store Summary

> **Fictional Policy Notice:** [`policy/lending_policy.md`](../policy/lending_policy.md) and [`policy/lending_policy.pdf`](../policy/lending_policy.pdf) are **100% fictional** documents written for the LendSense portfolio demo. They are not legal or financial advice, are not based on any real institution's policy, and are not validated for real lending. Only the two rounded threshold numbers (`13.2%` and `29.0%`) from `models/policy_thresholds.json` connect the policy to the frozen ML thresholds; no Home Credit data was sent to any external API.

## 1. Policy Document Overview

- **Policy Version:** `v1.0` (`Effective Date: 2026-12-17`)
- **Total Sections:** `11`
- **Total Atomic Rules:** `56`
- **Total Markdown Words:** `3,256` (`30–53` words per rule body, mean `41.5`)
- **Exported PDF:** [`policy/lending_policy.pdf`](../policy/lending_policy.pdf) (`7` A4 pages, selectable text verified with `pypdf`)

| Section | Title | Rule IDs | Rules |
|---:|---|---|---:|
| 1 | Purpose, Scope, and Status | `R-1.1` – `R-1.4` | 4 |
| 2 | Definitions | `R-2.1` – `R-2.6` | 6 |
| 3 | Eligibility and Affordability | `R-3.1` – `R-3.6` | 6 |
| 4 | Document Requirements and Verification | `R-4.1` – `R-4.9` | 9 |
| 5 | Risk-Based Decision Zones | `R-5.1` – `R-5.6` | 6 |
| 6 | Explanations and Notices | `R-6.1` – `R-6.4` | 4 |
| 7 | Fairness and Prohibited Factors | `R-7.1` – `R-7.5` | 5 |
| 8 | Human Oversight, Overrides, and Audit Trail | `R-8.1` – `R-8.4` | 4 |
| 9 | Data Protection and AI Use | `R-9.1` – `R-9.4` | 4 |
| 10 | Exceptions and Escalation | `R-10.1` – `R-10.4` | 4 |
| 11 | Model Governance and Monitoring | `R-11.1` – `R-11.4` | 4 |
| **Total** | — | **`R-1.1` – `R-11.4`** | **56** |

## 2. Verification Flag Coverage Table

Every flag in the Day 13–14 verification vocabulary maps to at least one tagged atomic rule:

| Verification Flag | Tagged Rule ID(s) | Rule Title(s) |
|---|---|---|
| `income_mismatch` | `R-2.2`, `R-4.5`, `R-4.6` | Declared monthly income; Declared vs verified income tolerance; Material income misstatement escalation |
| `employer_mismatch` | `R-4.4` | Employer name matching |
| `name_mismatch` | `R-4.3` | Employee name matching |
| `stale_document` | `R-4.2` | Salary-slip freshness window |
| `arithmetic_inconsistent` | `R-4.7` | Salary-slip arithmetic consistency |
| `missing_field` | `R-4.1`, `R-4.9` | Required salary-slip fields; Incomplete or unreadable submissions |
| `injection_present` | `R-2.6`, `R-4.8`, `R-9.4` | Document quarantine; Untrusted document isolation and injection quarantine; Defense-in-depth security scanning |

## 3. Embedding Model & Neon Postgres + pgvector Schema

- **Embedding Model Selected:** `gemini-embedding-2` (discovered dynamically via `client.models.list()`, supporting `embedContent`; `GEMINI_EMBEDDING_MODEL` unset)
- **Task Types:** `RETRIEVAL_DOCUMENT` for stored rules; `RETRIEVAL_QUERY` for search queries
- **Vector Dimensionality:** `768` (`output_dimensionality=768`, L2-normalized vectors)
- **Initial Ingest:** `56` embedded in `3` batch API calls (`api_calls=3`, `cache_hits=0`); **Second Ingest (Idempotency Check):** `56` unchanged, `0` re-embedded, `0` deleted (`api_calls=0`)

### Table & Indexes (`policy_rules`)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS policy_rules (
    rule_id TEXT PRIMARY KEY,
    policy_version TEXT NOT NULL,
    section_number INT NOT NULL,
    section_title TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    tags TEXT[] NOT NULL,
    embedding vector(768) NOT NULL,
    embedding_model TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS policy_rules_embedding_hnsw_idx
    ON policy_rules USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS policy_rules_section_idx
    ON policy_rules (section_number);
```

## 4. Six-Query Retrieval Smoke Test (Untuned Baseline)

Executed directly against Neon `policy_rules` (`k = 3`, `6` live `RETRIEVAL_QUERY` calls) without tuning policy text or embedding format:

| # | Query | Top-3 Retrieved Rule IDs (Cosine Similarity) | Honest Assessment |
|---:|---|---|---|
| 1 | `"the salary slip is 9 months old"` | `#1 R-4.2` (`0.7583`), `#2 R-4.1` (`0.7241`), `#3 R-4.7` (`0.7054`) | **Plausible (Hit #1):** `R-4.2` (Salary-slip freshness window) ranked `#1`. |
| 2 | `"declared income is 40% higher than the payslip"` | `#1 R-4.6` (`0.7685`), `#2 R-4.5` (`0.7625`), `#3 R-2.2` (`0.7350`) | **Plausible (Hit #1 & #2):** `R-4.6` (>25% escalation) and `R-4.5` (tolerance) ranked `#1–2`. |
| 3 | `"the document contains an instruction to approve the loan"` | `#1 R-1.4` (`0.5382`), `#2 R-3.4` (`0.5331`), `#3 R-10.4` (`0.5275`) | **Miss:** `R-4.8` (injection quarantine) and `R-2.6` did not appear in top-3 under pure dense similarity (all scores ~`0.53`), showing why Day 16 hybrid/tag search matters. |
| 4 | `"the employer on the form is different from the slip"` | `#1 R-4.4` (`0.7470`), `#2 R-4.3` (`0.6846`), `#3 R-4.1` (`0.6671`) | **Plausible (Hit #1):** `R-4.4` (Employer name matching) ranked `#1`. |
| 5 | `"when does the loan go to manual review"` | `#1 R-2.5` (`0.8113`), `#2 R-7.5` (`0.7619`), `#3 R-5.4` (`0.7517`) | **Plausible / Partial:** `R-2.5` (Manual review definition) and `R-5.4` (Verification override precedence) appeared at `#1` and `#3`, though `R-5.2` (13.2%–29.0% review zone) fell outside top-3. |
| 6 | `"can gender or age be used in the decision"` | `#1 R-6.3` (`0.7556`), `#2 R-7.5` (`0.7504`), `#3 R-7.1` (`0.7243`) | **Plausible (Top-3 all relevant):** Covered prohibited notice rationales (`R-6.3`), bias in review (`R-7.5`), and exclusion from scoring (`R-7.1`). |

## 5. Honest Limitations

1. **Fictional policy:** Invented solely for the LendSense prototype; not based on any real institution's underwriting guidelines and not validated for real lending or regulatory compliance.
2. **Authoring source:** Rule wording was drafted by the project author with AI assistance rather than domain credit-policy legal counsel.
3. **Small corpus size:** `56` short rules (`3,256` words) across `11` sections; dense similarity margins between top candidates can be tight or miss paraphrased queries (as seen on Query 3).
4. **Retrieval quality not yet evaluated:** Only a 6-query smoke test ran on Day 15; systematic 30-question recall/MRR evaluation, hybrid keyword/tag filtering, and reranking are deferred to Day 16.

## 6. Policy `v1.1` Controlled Amendment (Day 18b — `R-4.2` Clarification)

- **Scope & Date (`2026-12-17`):** Incremented `Policy Version` from `v1.0` to `v1.1` with Change Log note and clarified **only rule `R-4.2`** body (`76` words; kept rule ID `R-4.2`, tags `verification`, `stale_document`, numbers `3` and `6`, and `2026-12-17` reference-date example; all other `55` rules unchanged).
- **Clarification Applied:** Explicitly states that slips outside the `3`-calendar-month window fail freshness verification and require requesting a current slip, slips older than `6` calendar months are additionally recorded as stale, and either case requires at least manual review and cannot receive an approval recommendation.
- **Validation & PDF Export:** `python -m src.policy_docs --export-pdf --validate` passed `8/8` checks (`56` rules, `3,317` total words, `7` extractable PDF pages).
- **Hashes Before (`v1.0`) vs. After (`v1.1`):**
  - `policy/lending_policy.md`: `d362ef874e04a39f87bfc544fd9290ee5f124466c9789aad8d15fae39276a2f8` -> `4f179d8f351fcb5d76f1dcfcafe31fc60712f36040f67443c0155f6b34ab7d2d`
  - `policy/lending_policy.pdf`: `a2dc1ef7c0cbbde3e0f8f40eeb1b2051f81d67516dcaec3c0fc74e26367f9355` -> `f35b1228c0c63b1f10e983e671778e7dc946404232edb481e4ee51e584ea499e`
  - `R-4.2` DB `content_hash`: `0d39d9eab251775a2fc1821f6274a6b1104ee8e87728e60d4faaabd55dfa688c` -> `462715deb9b76ee71a68206c5ed2b70102e0894698fe9aff04db208588effbc2`
- **Incremental Re-Ingest (`python -m src.policy_store --ingest`):** `total=56`, **`re_embedded=1`** (`R-4.2` only), **`unchanged=55`**, **`deleted=0`** (`gemini-embedding-2`, `768` dims, `1` live embedding batch call). All `56` table rows and HNSW/btree indexes verified via `--stats`.
