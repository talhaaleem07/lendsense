# LendSense Architecture Diagrams

## 1. System Architecture

```mermaid
flowchart LR
  Browser["Officer Browser"] -->|"HTTPS + HttpOnly Cookie + CSRF"| BFF["Vercel Next.js BFF (sin1)"]
  BFF -->|"HTTPS + X-Gateway-Key + X-Client-IP + JWT"| API["Render FastAPI (singapore, 1 worker)"]
  API -->|"Pooled TLS (PgBouncer)"| NeonApp["Neon Postgres (app schema)"]
  API -->|"Pooled TLS (pgvector HNSW)"| NeonRules["Neon Postgres (public.policy_rules)"]
  API -->|"Structured Extraction, Embeddings, Memo"| Gemini["Google Gemini API"]
  API -->|"Startup Fetch + SHA-256 Verify"| GHRel["Private GitHub Release (Model Weights)"]
  CI["GitHub Actions CI"] -->|"Offline Tests, Ruff, Web Build, Docker"| API
```

---

## 2. ML Training & Evaluation Pipeline

```mermaid
flowchart LR
  Raw["Home Credit 5 Tables (307,511 rows)"] -->|"Stateless Split 85/15 (seed=42)"| Train["Train Parquet (261,384 rows)"]
  Raw -->|"Locked Until Day 11"| Test["Test Parquet (46,127 rows)"]
  Train -->|"Fold-Internal Prep & 5-Fold CV"| Models["LR (0.7693) / MLP (0.7685) / Tuned XGB (0.7861)"]
  Models -->|"5-Fold OOF"| Cal["Isotonic Calibration (ECE 0.0025 to 0.0005)"]
  Cal -->|"Cost 5:1, 0.5 review, 15% cap"| Pol["Frozen Policy Zones (13.2% / 29.0%)"]
  Pol -->|"Single Locked Evaluation"| Eval["Held-Out Test (0.7897 ROC-AUC, 0.27563 Cost/App)"]
```

---

## 3. LangGraph Underwriting Agent

```mermaid
flowchart TD
  Start(["__start__"]) --> Extract["extract (Gemini JSON + Regex Scanner)"]
  Extract --> Verify["verify (Deterministic Rules)"]
  Verify -->|"Missing/Unusable"| CannotProcess["cannot_process"]
  Verify -->|"Valid Slip"| Score["score (Frozen XGBoost + Isotonic)"]
  Score --> Explain["explain (TreeSHAP Top-5 Factors)"]
  Explain --> Policy["policy (Hybrid RAG + Deterministic Rules)"]
  Policy --> Memo["memo (LLM Draft or Template Fallback)"]
  CannotProcess --> Memo
  Memo --> HumanApproval["human_approval (Postgres Interrupt)"]
  HumanApproval -->|"Needs Four-Eyes"| SecondReview["second_review (Different Senior Officer)"]
  HumanApproval -->|"Single Officer Complete"| Finalize["finalize (Audit Log)"]
  SecondReview --> Finalize
  Finalize --> End(["__end__"])
```

---

## 4. Application Status & Decision State Machine

```mermaid
stateDiagram-v2
  [*] --> received
  received --> document_uploaded: Upload Valid Demo PDF
  document_uploaded --> scoring: Atomic Claim (POST /score)
  scoring --> document_uploaded: Failure or Stale Recovery
  scoring --> pending_review: Graph Reaches human_approval
  pending_review --> awaiting_second_review: Four-Eyes Required (First Officer)
  pending_review --> decided: Approve or Decline
  pending_review --> documents_requested: Request Documents
  pending_review --> escalated: Escalate to Senior Officer
  awaiting_second_review --> decided: Different Senior Officer
  awaiting_second_review --> documents_requested: Different Senior Officer
  awaiting_second_review --> escalated: Different Senior Officer
```

---

## 5. Trust Boundaries

```mermaid
flowchart TB
  subgraph Untrusted["Untrusted Inputs & Advisory Text"]
    PDF["Uploaded Salary-Slip PDF"]
    LLMOut["LLM Extraction & Draft Memo"]
  end
  subgraph Deterministic["Deterministic & Frozen Core"]
    Guard["PDF Size/Marker/Path Guard + Injection Scanner"]
    VerifyRules["Arithmetic, Freshness, Name/Employer Checks"]
    ML["Frozen XGBoost + Isotonic + Policy Thresholds"]
    RBAC["JWT RBAC + Four-Eyes + Hash-Chained Audit Log"]
  end
  PDF --> Guard --> LLMOut --> VerifyRules
  VerifyRules --> ML --> RBAC
```
