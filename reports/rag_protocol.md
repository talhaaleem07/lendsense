# Day 16: Pre-Registered Policy RAG Evaluation Protocol

- **Protocol Registration Date:** `2026-12-17`
- **Question File:** [`policy/eval_questions.json`](../policy/eval_questions.json)
- **Question File SHA-256:** `467d571518ad812bccbb9c24d79635aa5edf2dcefbb6cf80ec0e889bf4ca06e7`
- **Prompt Version:** `PROMPT_RAG_V1`
- **Prompt SHA-256:** `a1694467049b032ae34e045f90e235d0bd148dc54a627f7af784f4f06705d8ac`
- **Frozen Policy SHA-256 (`policy/lending_policy.md`):** `d362ef874e04a39f87bfc544fd9290ee5f124466c9789aad8d15fae39276a2f8`
- **Frozen DB `policy_rules` Snapshot SHA-256 (`56` rows):** `ccd3601c7114471eba908e49e5c097f4579e139e5a2b040a887659de5a6bbadd`

> **PRE-REGISTERED PROTOCOL RULE:** No changes to questions, gold labels, retrieval strategies, RRF constants, or generation prompt after the first evaluation run; any later experiment is reported as an exploratory extra.

## 1. Question Suite Counts (`30` Questions Total, Authored Before Any Retrieval Run)

| Category / Language | Count | Notes |
|---|---:|---|
| `paraphrase` (`en`) | 10 | Officer wording avoiding rule phrasing (`Q01`–`Q10`) |
| `scenario` (`en`) | 8 | Concrete case questions (`Q11`–`Q18`) |
| `multi_rule` (`en`) | 5 | Require 2–3 rules together (`Q19`–`Q23`) |
| `roman_urdu` (`roman_ur`) | 4 | Natural Pakistani Roman Urdu officer queries (`Q24`–`Q27`) |
| `out_of_scope` (`en`) | 3 | Topics absent from policy (`gold_rule_ids = []`, `Q28`–`Q30`) |
| **Total** | **30** | **26 `en`, 4 `roman_ur`; 27 in-scope + 3 out-of-scope; all 11 sections & 7 verification topics covered** |

## 2. Retrieval Strategies & `k` Values

1. **`dense`:** Cosine similarity search over `policy_rules` (`768`-dim `gemini-embedding-2`, `RETRIEVAL_QUERY`).
2. **`tfidf`:** `sklearn.feature_extraction.text.TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)` fitted over all `56` parsed rules (`rule title + body + section title`), ranked by cosine similarity.
3. **`hybrid`:** Reciprocal Rank Fusion (RRF) of `dense` and `tfidf` full 56-rule rankings with `k_rrf = 60` and equal weights (`1 / (60 + rank_dense) + 1 / (60 + rank_tfidf)`).
- **Evaluated `k` cutoffs:** `k = 1`, `k = 3`, `k = 5` for retrieval; `hybrid` at `k = 5` for answer generation.
- **No pre-eval heuristics:** No query translation, query expansion, or tag-based reranking is permitted in the headline protocol.

## 3. Pre-Registered Metrics

- **Retrieval (`27` in-scope questions; `3` out-of-scope reported separately):** `hit@1`, `hit@3`, `hit@5` (at least one gold rule in top-`k`) with Wilson `95%` confidence intervals, strict `all-gold@5` recall on `multi_rule` (`5` questions), `MRR`, breakdowns by type/language/section, paired `dense` vs `hybrid` comparison, failure table for misses from top-3, and injection-style question breakdown.
- **Answer Generation (`hybrid`, `k = 5`, `30` questions, `temperature = 0.0`):** Citation validity rate, gold-citation rate (in-scope), full-gold citation rate (`multi_rule`), out-of-scope abstention accuracy (`can_answer=false`) and in-scope false abstention rate, deterministic `unsupported_number` count, status distribution and retry counts, latency, and API calls vs disk cache hits.
