# FinSight AI — Development Roadmap

## 1. Phased Delivery Overview

| Phase | Focus Area | Primary Roles | Status |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Research Framing, Dataset Strategy, Experimental Design, Architecture | All Roles | **Complete** |
| **Phase 2** | Repo Scaffolding, PostgreSQL Schema, ETL & SQL Analytics | Data Analyst, AI/ML Engineer | **Complete** |
| **Phase 3** | Leakage-Free Features, NetworkX Graph Engine, ML & Anomaly Benchmarks | Data Scientist, AI/ML Engineer | **Complete (Pending Approval)** |
| **Phase 4** | TreeSHAP Explainability & Grounded RAG Investigation Assistant | AI/ML Engineer, GenAI Engineer | Planned |
| **Phase 5** | FastAPI Backend, React Analyst Workbench, End-to-End Audit & Final Report | AI/ML Engineer, GenAI Engineer, Data Analyst | Planned |

---

## 2. Detailed Milestones & Verification Gates

### Phase 1: Foundation & Research Design (Current)
- **Deliverables**: `PROJECT_CHARTER.md`, `RESEARCH_PROPOSAL.md`, `DATASET_STRATEGY.md`, `EXPERIMENTAL_DESIGN.md`, `SYSTEM_ARCHITECTURE.md`, `DEVELOPMENT_ROADMAP.md`.
- **Exit Gate**: Stakeholder review and approval of scope, leakage controls, dataset selection, and experimental matrix.

### Phase 2: Data Engineering, PostgreSQL & SQL Analytics
- **Milestones**:
  - **M2.1**: Initialize Python project structure, configuration management, deterministic logging, and PostgreSQL schema (`transactions`, `entities`, `graph_edges`, `model_predictions`, `shap_explanations`, `investigation_cases`, `knowledge_docs`).
  - **M2.2**: Implement deterministic ETL and chronological splitting (`train` / `val` / `test`) for **IEEE-CIS** (primary) and **IBM AML HI-Small** (secondary graph slice).
  - **M2.3**: Build automated leakage assertion suite (`max(train_ts) < min(val_ts) < min(test_ts)`, zero ID overlap) and core SQL analytical views (KPIs, velocity cohorts, rule-based baseline **E1**).
- **Exit Gate**: Data quality report + verified zero-leakage split checks + SQL analytics queries passing tests.

### Phase 3: ML, Anomaly Detection & NetworkX Graph Engine
- **Milestones**:
  - **M3.1**: Implement leakage-free tabular preprocessing & baseline models (**E2a–E2c**: Logistic Regression, Random Forest, XGBoost) and unsupervised anomaly baselines (**E3a–E3b**: Isolation Forest, LOF/PCA).
  - **M3.2**: Implement causal trailing-window NetworkX graph builder and structural feature extractor (degree, weighted velocity, PageRank, clustering, component size, cycle/fan-out motifs) and verify zero future-edge access.
  - **M3.3**: Execute **E4** (Tabular + NetworkX + XGBoost), **E5** (Calibrated Hybrid Fusion), and diagnostic leakage audit (**H3**), computing PR-AUC, Recall@Fixed-FPR, Precision@K, Brier/ECE, and bootstrap CIs on `Test`.
- **Exit Gate**: Reproducible experiment logs confirming empirically measured ablation deltas with no data leakage.

### Phase 4: Explainable AI (SHAP) & Grounded RAG Investigation Assistant
- **Milestones**:
  - **M4.1**: Implement TreeSHAP attribution pipeline (**E6**), additivity/perturbation faithfulness checks, and temporal attribution stability analysis.
  - **M4.2**: Curate regulatory/typology RAG corpus (FATF/FinCEN red flags, graph motif playbooks, SAR templates) and index embeddings in PostgreSQL (`pgvector` or lightweight local index).
  - **M4.3**: Build JSON Evidence Contract builder, guardrailed LLM synthesis pipeline, and numeric/entity grounding validator; run **E7** ablation (unconstrained vs. contract-grounded RAG).
- **Exit Gate**: Verified SHAP faithfulness checks + documented RAG grounding/hallucination evaluation on sampled alerts.

### Phase 5: React Workbench, API Integration & Final Validation
- **Milestones**:
  - **M5.1**: Implement FastAPI endpoints serving analytics KPIs, prioritized alert queue, NetworkX 2-hop ego-subgraph JSON, SHAP explanations, and on-demand RAG investigation copilot.
  - **M5.2**: Build React Analyst Workbench (Analytics Dashboard, Alert Queue, Case Workspace with interactive graph + SHAP charts + Investigation Copilot).
  - **M5.3**: End-to-end integration tests, latency/token-cost profiling, and final research & engineering report.
- **Exit Gate**: Passing backend/UI verification tests and complete reproducible documentation of observed results.

---

## 3. Risk Register & Mitigations

| Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| **Temporal or Graph Data Leakage** | Medium | Critical | Enforce chronological splits, causal `[t-W, t)` graph queries, and automated pre-training leakage assertions. |
| **NetworkX Memory / Runtime Bottlenecks** | Medium | High | Scope graph construction to trailing sliding windows (`W`) and contiguous chronological slices for IBM AML; cache entity summaries in PostgreSQL. |
| **Extreme Class Imbalance & Concept Drift** | High | High | Evaluate primarily via PR-AUC, Precision@K, and Recall@Fixed-FPR; pair calibrated XGBoost with unsupervised anomaly signals and rolling temporal checks. |
| **LLM Hallucination in Investigation Briefs** | Medium | Critical | Enforce strict JSON Evidence Contract, cite `[DOC-ID]` chunks, and run post-generation regex/entity verification against contract values. |
| **Scope Creep / Over-Engineering** | Medium | Medium | Reject unrequested distributed frameworks (Spark/Kafka/GNN clusters); stick strictly to Python, SQL, Pandas, Scikit-learn, XGBoost, NetworkX, SHAP, LLM APIs, React, PostgreSQL. |
