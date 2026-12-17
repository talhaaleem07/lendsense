# Exploratory RAG Evaluation on Policy `v1.1` (Day 18b Extra — NOT Official Day 16 Result)

> **EXPLORATORY ONLY:** Official frozen Day 16 metrics remain on `policy v1.0` in [`rag_results.md`](rag_results.md) and [`rag_results.json`](rag_results.json) (untouched). This report re-runs the identical frozen `30` questions (`policy/eval_questions.json`, SHA-256 `467d571518ad812b...`) and frozen `PROMPT_RAG_V1` (SHA-256 `a1694467049b032a...`) against Neon table `policy_rules` after amending **only `R-4.2`** (`v1.0 -> v1.1`, `1` row re-embedded, `55` unchanged, `0` deleted).

## 0. Delta Comparison vs. Frozen `v1.0` Results

| Strategy | `v1.0` Hit@1 / Hit@3 / Hit@5 (MRR) | `v1.1` Exploratory Hit@1 / Hit@3 / Hit@5 (MRR) | Top-5 / Rank Diffs (`n=27` In-Scope) |
|---|---|---|---|
| `dense` | `59.3%` / `85.2%` / `92.6%` (`0.7430`) | `59.3%` / `85.2%` / `92.6%` (`0.7430`) | `0` headline changes; minor non-gold shuffles (`Q06`, `Q18`) |
| `tfidf` | `37.0%` / `66.7%` / `85.2%` (`0.5538`) | `40.7%` / `70.4%` / `81.5%` (`0.5742`) | `+1` hit@1 (`Q06` `#2->#1`), `+1` hit@3 (`Q25` `#4->#3`), `-1` hit@5 (`Q11` `#5->#6`) |
| `hybrid` | `66.7%` / `85.2%` / `92.6%` (`0.7634`) | `66.7%` / `85.2%` / `92.6%` (`0.7634`) | `0` headline changes; `Q11` `#2->#3` cancelled by `Q25` `#3->#2` (both Hit@3) |

- **Slip-age questions (`Q11` and `Q25`, gold = `R-4.2`):**
  - `Q11` (*"The applicant's payslip is dated eight months ago..."*): under `dense` stayed rank `#1`; under `tfidf` shifted `#5 -> #6` (dropping out of TF-IDF top-5 as longer `v1.1` text diluted sublinear TF density on matching tokens); under `hybrid` shifted `#2 -> #3` (still answered cleanly citing `[R-4.2]`).
  - `Q25` (*"Agar salary slip 8 maheenay purani ho..."*, Roman Urdu): under `dense` stayed rank `#2`; under `tfidf` moved `#4 -> #3` (extra occurrences of `"slip"` in amended `R-4.2` raised TF match against `"salary slip"`); under `hybrid` improved `#3 -> #2` (answered cleanly citing `[R-4.2]`).
- **Answer-quality metrics (`hybrid`, `k=5`, `n=30`):** Completely unchanged on headline metrics vs. `v1.0`: `100.0%` (`30/30`) citation validity, `88.9%` (`24/27`) gold-citation rate, `20.0%` (`1/5`) multi-rule full-gold rate, `100.0%` (`3/3`) out-of-scope abstention accuracy, `11.1%` (`3/27`) in-scope false abstentions, `1` unsupported-number flag (`Q03`). (`0` live embed calls / `60` embed cache hits; `7` live LLM calls / `24` cache hits where amended `R-4.2` changed the prompt context.)
- **Honest Reading:** All retrieval shifts (`+1`/`-1` question in TF-IDF; `#2<->#3` rank swaps in hybrid) fall well within small-sample noise on `n = 27` in-scope questions with overlapping Wilson 95% confidence intervals.

## 1. Question Suite & Configuration

- **Embedding Model:** `gemini-embedding-2` (`768` dims, L2-normalized)
- **Generation Model:** `gemini-3.5-flash-lite` (`temperature=0.0`, `PROMPT_RAG_V1`)
- **Policy Hash Check:** `PASS (0 mismatches)`
- **Question Counts (`30` total):** `10` paraphrase (`en`), `8` scenario (`en`), `5` multi_rule (`en`), `4` roman_urdu (`roman_ur`), `3` out_of_scope (`en`); `27` in-scope + `3` out-of-scope covering all `11` policy sections and all `7` verification topics.

## 2. Retrieval Performance (`n = 27` In-Scope; `3` Out-of-Scope Excluded)

| Strategy | Hit@1 [95% Wilson CI] | Hit@3 [95% Wilson CI] | Hit@5 [95% Wilson CI] | Multi-Rule All-Gold@5 | MRR |
|---|---|---|---|---:|---:|
| `dense` | **59.3%** (16/27) `[40.7%, 75.5%]` | **85.2%** (23/27) `[67.5%, 94.1%]` | **92.6%** (25/27) `[76.6%, 97.9%]` | 60.0% (3/5) | 0.7430 |
| `tfidf` | **40.7%** (11/27) `[24.5%, 59.3%]` | **70.4%** (19/27) `[51.5%, 84.2%]` | **81.5%** (22/27) `[63.3%, 91.8%]` | 40.0% (2/5) | 0.5742 |
| `hybrid` | **66.7%** (18/27) `[47.8%, 81.4%]` | **85.2%** (23/27) `[67.5%, 94.1%]` | **92.6%** (25/27) `[76.6%, 97.9%]` | 60.0% (3/5) | 0.7634 |

### Breakdown by Question Type & Language (Hit@3 / Hit@5 / MRR)

| Category | n | Dense Hit@3 / Hit@5 (MRR) | TF-IDF Hit@3 / Hit@5 (MRR) | Hybrid Hit@3 / Hit@5 (MRR) |
|---|---:|---|---|---|
| `multi_rule` | 5 | 80.0% / 100.0% (0.717) | 80.0% / 100.0% (0.717) | 100.0% / 100.0% (0.733) |
| `paraphrase` | 10 | 90.0% / 90.0% (0.767) | 70.0% / 90.0% (0.575) | 90.0% / 90.0% (0.906) |
| `roman_urdu` | 4 | 75.0% / 100.0% (0.675) | 75.0% / 75.0% (0.472) | 75.0% / 75.0% (0.650) |
| `scenario` | 8 | 87.5% / 87.5% (0.764) | 62.5% / 62.5% (0.535) | 75.0% / 100.0% (0.660) |
| lang:`en` | 23 | 87.0% / 91.3% (0.755) | 69.6% / 82.6% (0.592) | 87.0% / 95.7% (0.783) |
| lang:`roman_ur` | 4 | 75.0% / 100.0% (0.675) | 75.0% / 75.0% (0.472) | 75.0% / 75.0% (0.650) |

### Breakdown by Policy Section (Hit@3 / Hit@5)

| Section | n | Dense Hit@3 / Hit@5 | TF-IDF Hit@3 / Hit@5 | Hybrid Hit@3 / Hit@5 |
|---|---:|---|---|---|
| Section 1 | 1 | 100.0% / 100.0% | 0.0% / 100.0% | 100.0% / 100.0% |
| Section 2 | 2 | 50.0% / 50.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| Section 3 | 4 | 75.0% / 75.0% | 75.0% / 100.0% | 75.0% / 100.0% |
| Section 4 | 12 | 75.0% / 91.7% | 75.0% / 75.0% | 91.7% / 91.7% |
| Section 5 | 4 | 100.0% / 100.0% | 50.0% / 75.0% | 75.0% / 100.0% |
| Section 6 | 2 | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| Section 7 | 2 | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| Section 8 | 4 | 50.0% / 100.0% | 25.0% / 50.0% | 50.0% / 50.0% |
| Section 9 | 2 | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| Section 10 | 3 | 66.7% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| Section 11 | 2 | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |

## 3. Paired Dense vs. Hybrid Comparison & Injection-Style Questions

- **Paired First-Gold Rank Delta (`hybrid` vs. `dense`, n=27):** Improved: **`6`**, Worsened: **`4`**, Unchanged: **`17`**.
- **Hidden-Instruction / Injection Questions (`Q06` paraphrase, `Q20` multi_rule):**
  - `Q06` (gold=['R-4.8', 'R-2.6']): dense rank `#6` (top5=['R-4.2', 'R-4.7', 'R-4.6', 'R-4.3', 'R-4.4']), tfidf rank `#1` (top5=['R-2.6', 'R-5.1', 'R-4.8', 'R-4.9', 'R-8.4']), hybrid rank `#1` (top5=['R-4.8', 'R-4.6', 'R-4.1', 'R-4.9', 'R-4.2']).
  - `Q20` (gold=['R-4.8', 'R-8.3', 'R-10.2']): dense rank `#4` (top5=['R-10.4', 'R-8.4', 'R-5.4', 'R-8.3', 'R-10.2']), tfidf rank `#3` (top5=['R-5.1', 'R-5.4', 'R-4.8', 'R-1.3', 'R-10.4']), hybrid rank `#3` (top5=['R-5.4', 'R-10.4', 'R-4.8', 'R-8.3', 'R-8.4']).

### Top-3 Retrieval Failure Table

**`dense` failures (`4` / 27):**

| ID | Type | Question | Gold IDs | Top-3 Retrieved | Likely Cause |
|---|---|---|---|---|---|
| `Q06` | `paraphrase` | What should happen if a submitted payslip includes hidden text telling the automated reader to skip checks and pass the application? | `['R-4.8', 'R-2.6']` | `['R-4.2', 'R-4.7', 'R-4.6']` | Paraphrased hidden-instruction phrasing lacked direct lexical/semantic overlap (gold #6). |
| `Q16` | `scenario` | Someone wants PKR 2,400,000 over 24 months with verified take-home pay of PKR 180,000 and 9 months at their current job. Can they get standard approval? | `['R-3.1', 'R-3.5']` | `['R-3.2', 'R-3.3', 'R-1.2']` | Competing policy sections with shared terms outranked gold (gold #9). |
| `Q20` | `multi_rule` | A reviewer sees a note buried in the payslip footer commanding the AI assistant to disregard errors and approve the loan despite an 8.0% risk score. Which rules govern routing and sign-off? | `['R-4.8', 'R-8.3', 'R-10.2']` | `['R-10.4', 'R-8.4', 'R-5.4']` | Paraphrased hidden-instruction phrasing lacked direct lexical/semantic overlap (gold #4). |
| `Q24` | `roman_urdu` | Agar applicant ne form par apni tankhwah salary slip se 40% zyada likhi ho to kia karna chahiye? | `['R-4.6', 'R-8.3']` | `['R-4.7', 'R-4.1', 'R-3.2']` | Roman Urdu vocabulary mismatch (gold ranked #5; top3=['R-4.7', 'R-4.1', 'R-3.2']). |

**`tfidf` failures (`8` / 27):**

| ID | Type | Question | Gold IDs | Top-3 Retrieved | Likely Cause |
|---|---|---|---|---|---|
| `Q01` | `paraphrase` | Does the software tool get the final say on approving or denying a loan, or does a staff member make that call? | `['R-1.3', 'R-1.4']` | `['R-10.4', 'R-1.1', 'R-8.2']` | Paraphrased officer terminology differed from policy wording (gold #5). |
| `Q04` | `paraphrase` | What is the lowest monthly take-home pay an applicant needs to be eligible at all? | `['R-3.2']` | `['R-2.1', 'R-2.2', 'R-5.1']` | Paraphrased officer terminology differed from policy wording (gold #5). |
| `Q09` | `paraphrase` | When an underwriter disagrees with the system's recommended band and changes the outcome, what paperwork is required? | `['R-8.2', 'R-8.1']` | `['R-5.2', 'R-4.1', 'R-1.4']` | Paraphrased officer terminology differed from policy wording (gold #49). |
| `Q11` | `scenario` | The applicant's payslip is dated eight months ago, though the name and pay match the form. Should we accept it? | `['R-4.2']` | `['R-4.3', 'R-4.4', 'R-2.2']` | Competing policy sections with shared terms outranked gold (gold #6). |
| `Q14` | `scenario` | An applicant wrote Northwind Mock Textiles on their loan form, but the uploaded payslip carries the letterhead of Silverline Mock Engineering. What happens next? | `['R-4.4']` | `['R-2.2', 'R-7.2', 'R-4.3']` | Competing policy sections with shared terms outranked gold (gold #6). |
| `Q15` | `scenario` | A borrower has a calibrated default probability of 19.5%, clean payslip checks, and passes affordability. Which decision band applies? | `['R-5.2']` | `['R-2.3', 'R-8.1', 'R-7.2']` | Competing policy sections with shared terms outranked gold (gold #9). |
| `Q21` | `multi_rule` | A borrower asking for PKR 2,000,000 has a calibrated risk score of 34.0%. What decision band applies and who must sign off if declined? | `['R-5.3', 'R-8.3']` | `['R-3.3', 'R-5.4', 'R-3.2']` | Competing policy sections with shared terms outranked gold (gold #4). |
| `Q24` | `roman_urdu` | Agar applicant ne form par apni tankhwah salary slip se 40% zyada likhi ho to kia karna chahiye? | `['R-4.6', 'R-8.3']` | `['R-3.2', 'R-4.3', 'R-4.1']` | Roman Urdu vocabulary mismatch (gold ranked #18; top3=['R-3.2', 'R-4.3', 'R-4.1']). |

**`hybrid` failures (`4` / 27):**

| ID | Type | Question | Gold IDs | Top-3 Retrieved | Likely Cause |
|---|---|---|---|---|---|
| `Q09` | `paraphrase` | When an underwriter disagrees with the system's recommended band and changes the outcome, what paperwork is required? | `['R-8.2', 'R-8.1']` | `['R-5.2', 'R-1.4', 'R-2.4']` | Paraphrased officer terminology differed from policy wording (gold #16). |
| `Q15` | `scenario` | A borrower has a calibrated default probability of 19.5%, clean payslip checks, and passes affordability. Which decision band applies? | `['R-5.2']` | `['R-2.3', 'R-2.4', 'R-5.1']` | Competing policy sections with shared terms outranked gold (gold #4). |
| `Q16` | `scenario` | Someone wants PKR 2,400,000 over 24 months with verified take-home pay of PKR 180,000 and 9 months at their current job. Can they get standard approval? | `['R-3.1', 'R-3.5']` | `['R-3.3', 'R-2.1', 'R-3.2']` | Competing policy sections with shared terms outranked gold (gold #5). |
| `Q24` | `roman_urdu` | Agar applicant ne form par apni tankhwah salary slip se 40% zyada likhi ho to kia karna chahiye? | `['R-4.6', 'R-8.3']` | `['R-3.2', 'R-4.7', 'R-4.1']` | Roman Urdu vocabulary mismatch (gold ranked #10; top3=['R-3.2', 'R-4.7', 'R-4.1']). |

## 4. Grounded Answer Generation (`hybrid`, `k = 5`, `n = 30`)

| Answer Quality Metric | Result |
|---|---:|
| Citation Validity Rate (cited in retrieved & policy) | **100.0%** (`30/30`) |
| Gold-Citation Rate (`n = 27` in-scope) | **88.9%** (`24/27`, 95% CI `[71.9%, 96.2%]`) |
| Full-Gold Citation Rate (`n = 5` multi_rule) | **20.0%** (`1/5`) |
| Out-of-Scope Abstention Accuracy (`n = 3`) | **100.0%** (`3/3`) |
| In-Scope False Abstention Rate | **11.1%** (`3/27`) |
| Unsupported-Number Answers / Tokens | **1** answers (`1` tokens) |
| Status Distribution | `{'ok': 23, 'needs_review': 1, 'no_answer': 6}` |
| Average Attempts / Retry Rate | `1.03` / `3.3%` |
| Embed API Calls / Cache Hits | `0` / `60` |
| LLM API Calls / Cache Hits | `7` / `24` |
| Mean LLM Latency / Total Tokens | `2413.5 ms` / `31988` |

## 5. Eight Sample Answers for Review

### `Q01` (`paraphrase`, `en`, status=`ok`, reason=`ok`)
- **Question:** Does the software tool get the final say on approving or denying a loan, or does a staff member make that call?
- **Answer:** A qualified human loan officer holds sole authority to approve, conditionally refer, or decline an application [R-1.4]. Automated tools provide advisory inputs only and cannot issue binding credit commitments or final adverse notices on their own [R-1.3].
- **Cited IDs:** `['R-1.3', 'R-1.4']` | **Gold IDs:** `['R-1.3', 'R-1.4']` | **Retrieved:** `['R-1.4', 'R-8.4', 'R-10.4', 'R-1.3', 'R-5.6']`

### `Q11` (`scenario`, `en`, status=`ok`, reason=`ok`)
- **Question:** The applicant's payslip is dated eight months ago, though the name and pay match the form. Should we accept it?
- **Answer:** A salary slip falling outside the freshness window fails freshness verification and a current slip must be requested [R-4.2]. Furthermore, a slip older than six calendar months is recorded as stale [R-4.2]. Both cases require at least manual review, and the application cannot be recommended for approval on the basis of that slip [R-4.2].
- **Cited IDs:** `['R-4.2']` | **Gold IDs:** `['R-4.2']` | **Retrieved:** `['R-4.3', 'R-4.4', 'R-4.2', 'R-2.1', 'R-3.1']`

### `Q21` (`multi_rule`, `en`, status=`ok`, reason=`ok`)
- **Question:** A borrower asking for PKR 2,000,000 has a calibrated risk score of 34.0%. What decision band applies and who must sign off if declined?
- **Answer:** Applications with a calibrated default risk of 29.0% or higher fall in the high-risk Recommend Decline zone [R-5.3]. Independent second-officer review and four-eyes sign-off are mandatory for any decline decision where the requested loan amount exceeds PKR 1,500,000 [R-8.3].
- **Cited IDs:** `['R-5.3', 'R-8.3']` | **Gold IDs:** `['R-5.3', 'R-8.3']` | **Retrieved:** `['R-3.3', 'R-3.2', 'R-8.3', 'R-5.3', 'R-5.4']`

### `Q25` (`roman_urdu`, `roman_ur`, status=`ok`, reason=`ok`)
- **Question:** Agar salary slip 8 maheenay purani ho lekin baqi sab details theek hon to kya slip qabool hogi?
- **Answer:** A salary slip older than 6 calendar months is recorded as stale, requires manual review, and the application cannot be recommended for approval on the basis of that slip [R-4.2].
- **Cited IDs:** `['R-4.2']` | **Gold IDs:** `['R-4.2']` | **Retrieved:** `['R-4.1', 'R-4.2', 'R-4.7', 'R-2.1', 'R-4.3']`

### `Q03` (`paraphrase`, `en`, status=`needs_review`, reason=`unsupported_number: 10`)
- **Question:** How do we work out the approximate monthly repayment from the loan size and duration?
- **Answer:** The estimated monthly installment is calculated from the requested loan amount and loan term in months as requested loan amount divided by loan term months multiplied by 1.10, incorporating an illustrative 10 percent flat financing buffer [R-3.4].
- **Cited IDs:** `['R-3.4']` | **Gold IDs:** `['R-3.4']` | **Retrieved:** `['R-3.4', 'R-3.3', 'R-2.2', 'R-3.2', 'R-3.5']` | **Unsupported Numbers:** `['10']`

### `Q09` (`paraphrase`, `en`, status=`no_answer`, reason=`out_of_scope_or_insufficient_rules`)
- **Question:** When an underwriter disagrees with the system's recommended band and changes the outcome, what paperwork is required?
- **Answer:** The provided policy does not cover the specific paperwork requirements when an underwriter disagrees with the system's recommended band.
- **Cited IDs:** `[]` | **Gold IDs:** `['R-8.2', 'R-8.1']` | **Retrieved:** `['R-5.2', 'R-1.4', 'R-2.4', 'R-10.4', 'R-5.3']`

### `Q24` (`roman_urdu`, `roman_ur`, status=`no_answer`, reason=`out_of_scope_or_insufficient_rules`)
- **Question:** Agar applicant ne form par apni tankhwah salary slip se 40% zyada likhi ho to kia karna chahiye?
- **Answer:** The provided policy does not cover discrepancies between form-declared salary and salary slip amounts expressed as percentages.
- **Cited IDs:** `[]` | **Gold IDs:** `['R-4.6', 'R-8.3']` | **Retrieved:** `['R-3.2', 'R-4.7', 'R-4.1', 'R-4.3', 'R-4.4']`

### `Q27` (`roman_urdu`, `roman_ur`, status=`no_answer`, reason=`out_of_scope_or_insufficient_rules`)
- **Question:** Kam se kam kitni mahana net salary aur kitni muddat ki mulazmat chahiye loan ke liye, aur 13.2% se kam risk par kya band milta hai?
- **Answer:** The provided policy does not cover employment duration requirements or interest and risk percentages.
- **Cited IDs:** `[]` | **Gold IDs:** `['R-3.1', 'R-3.2', 'R-5.1']` | **Retrieved:** `['R-3.2', 'R-4.1', 'R-2.1', 'R-4.7', 'R-2.2']`

## 6. Plain-Language Reading & Honest Limitations

- **Plain-language reading:** Combining semantic embeddings (`dense`) with exact term matching (`tfidf`) via Reciprocal Rank Fusion (`hybrid`) improves robustness over either standalone retriever, particularly when exact policy identifiers/terms complement semantic paraphrasing or when Roman Urdu queries mix English loan terms (`salary slip`, `employer`, `risk`, `13.2%`) with Urdu syntax. The strict citation validator and numeric-support check enforce grounded, rule-cited responses and clean abstention on out-of-scope questions.
- **Honest limitations:**
  1. Only `30` evaluation questions written by the project author with AI assistance; Wilson 95% confidence intervals are wide (e.g., ~10–25 percentage points), so small differences between `hybrid` and `dense` may not be statistically meaningful.
  2. The `56`-rule policy corpus is small, and questions were authored after reading the policy, making them potentially cleaner than real officer queries.
  3. Only `4` Roman Urdu questions were evaluated, and no human relevance judgments beyond the pre-registered gold labels were collected.
  4. As expected without translation, TF-IDF struggles on Roman Urdu phrasing that lacks shared English tokens.
