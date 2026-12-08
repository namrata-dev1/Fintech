# FinSight AI — System Architecture

## 1. Architectural Principles
1. **Modular Monolith over Premature Microservices**: Core Python services (`analytics`, `features`, `graph`, `models`, `explain`, `rag`, `api`) live in clean, testable packages backed by a single **PostgreSQL** instance, avoiding Kafka/Spark/multi-DB overhead while remaining production-structured.
2. **Two-Tier Execution Path**:
   - **Tier 1 (Fast Scoring Path)**: Tabular + pre-computed/trailing-window graph features -> XGBoost + Anomaly scoring -> calibrated risk tier persisted in PostgreSQL.
   - **Tier 2 (On-Demand Investigation Path)**: Triggered for flagged alerts (`Medium`/`High` risk) -> extracts TreeSHAP attributions + 1-to-2 hop NetworkX suspect subgraph -> builds strict JSON Evidence Contract -> executes RAG retrieval + LLM synthesis -> stores auditable case dossier.
3. **Strict Leakage & Grounding Boundaries**: Ground-truth `is_fraud` labels are isolated from inference features and RAG payloads; LLMs receive only verified numeric/structural facts and retrieved SOP/typology passages.

---

## 2. End-to-End Component Diagram

```mermaid
flowchart LR
    subgraph DataLayer["Data & Analytics Layer (PostgreSQL + SQL)"]
        RAW[("Raw Datasets\n(IEEE-CIS / IBM AML)")] --> ETL["Python / Pandas ETL\n& Temporal Splitter"]
        ETL --> PG_TX[("PostgreSQL\ntransactions, entities,\ngraph_edges")]
        PG_TX --> SQL_KPI["SQL Analytics Views\n(Velocity, Cohorts, KPIs)"]
    end

    subgraph Intelligence["ML, Graph & XAI Engine (Python)"]
        PG_TX --> FEAT["Leakage-Free Feature\n& Trailing-Window\nNetworkX Builder"]
        FEAT --> ML["XGBoost + Scikit-learn\nAnomaly & Calibration"]
        ML --> PG_PRED[("PostgreSQL\nmodel_predictions")]
        ML --> SHAP_ENG["TreeSHAP Attribution\n& Subgraph Extractor"]
        SHAP_ENG --> EVIDENCE["JSON Evidence Contract\n(SHAP + SQL + Graph)"]
    end

    subgraph GenAI["GenAI Investigation Copilot"]
        CORPUS["Typology & SOP Docs\n(FATF, FinCEN, Playbooks)"] --> VEC[("pgvector / Vector Index\nin PostgreSQL")]
        EVIDENCE --> RAG["RAG Retriever\n& Guardrailed Prompt"]
        VEC --> RAG
        RAG --> LLM["LLM API\n(Structured Brief / SAR)"]
        LLM --> VERIFY["Citation & Numeric\nGrounding Validator"]
        VERIFY --> PG_CASE[("PostgreSQL\ninvestigation_cases")]
    end

    subgraph Presentation["Analyst Workbench (React)"]
        SQL_KPI --> API["Python REST API\n(FastAPI)"]
        PG_PRED --> API
        PG_CASE --> API
        API --> UI["React Dashboard\n(Analytics, Alert Queue,\nNetwork Graph, SHAP, Copilot)"]
    end
```

---

## 3. Detailed Module Design

### Module 1: Financial Transaction Analytics (SQL, PostgreSQL, Pandas)
- **Storage**: Normalized `transactions`, `entities`, and `graph_edges` tables indexed by `(event_ts, tx_id)` and `(src_entity_id, event_ts)`.
- **SQL Analytical Layer**: Parameterized SQL views/queries powering volume/fraud trends, amount percentiles, channel breakdown, entity velocity ($1\text{h}$, $24\text{h}$, $7\text{d}$ rolling windows), and alert-queue workload KPIs.

### Module 2: ML Fraud & Anomaly Detection (Python, Scikit-learn, XGBoost)
- **Pipeline Isolation**: Scikit-learn `Pipeline` / `ColumnTransformer` fit strictly on the chronological `train` partition and serialized with version metadata.
- **Supervised Model**: `XGBClassifier` with `scale_pos_weight` or focal/weighted log-loss tuning on `validation`.
- **Unsupervised Anomaly Branch**: `IsolationForest` (and LOF/PCA comparator during offline research) producing normalized anomaly scores used both standalone and in calibrated hybrid fusion (`CalibratedClassifierCV` / IsotonicRegression on `validation`).

### Module 3: Graph-Based Fraud Network Discovery (NetworkX, Python)
- **Graph Model**: Heterogeneous/bipartite entity graph linking `card`/`account` $\leftrightarrow$ `device`/`email_domain`/`address` (IEEE-CIS) and directed `account` $\rightarrow$ `account` fund flows (IBM AML).
- **Causal Windowing**: Trailing-window subgraphs $[t - W, t)$ maintain strict temporal causality.
- **Extracted Motifs & Features**:
  - Node-level: in/out degree, weighted transaction velocity, PageRank, local clustering coefficient, connected component size.
  - Structural alerts: shared-device fan-in, rapid fan-out (mule scatter), short directed cycles (round-tripping), 2-hop ego-network visualization payload (nodes + edges JSON for React rendering).

### Module 4: Explainable AI (SHAP)
- **Engine**: `shap.TreeExplainer` over the trained XGBoost model.
- **Outputs**:
  - Global summaries (mean $|\text{SHAP}|$ grouped by tabular vs. NetworkX features).
  - Local explanations per flagged transaction: `base_value`, `predicted_prob`, and top-$k$ positive/negative feature contributions serialized into `shap_explanations`.

### Module 5: GenAI Investigation Assistant (RAG + LLM APIs)
- **Vector Store**: `pgvector` extension inside PostgreSQL (or lightweight local FAISS/numpy index if `pgvector` is unavailable), storing chunked AML/fraud typologies and investigation SOPs—avoiding a separate vector database service.
- **JSON Evidence Contract**: Before calling the LLM API, the backend assembles a deterministic, schema-validated JSON payload containing:
  1. Transaction summary & SQL entity velocity stats
  2. Model risk score, anomaly score, and risk tier
  3. Top-$k$ SHAP feature attributions (exact numeric values + feature contributions)
  4. NetworkX ego-subgraph summary (component size, shared entities, cycle/fan-out flags)
- **Prompt & Guardrails**:
  - System instruction forbids inventing numbers, entity IDs, or external facts outside the JSON Evidence Contract and retrieved `[DOC-ID]` passages.
  - Post-generation validator checks that numeric figures and entity IDs mentioned in the brief exist in the Evidence Contract, flagging or regenerating unsupported claims.

### Presentation Layer: React Investigation Workbench
- **Views**:
  1. **Executive & Fraud Analytics**: KPI cards, temporal fraud/alert volume charts, cohort filters.
  2. **Alert Triage Queue**: Prioritized transactions sorted by calibrated hybrid score / expected loss exposure.
  3. **Case Investigation Workspace**: Transaction details, interactive NetworkX subgraph view, SHAP waterfall/bar explanation chart, and GenAI Investigation Copilot panel (on-demand brief + SAR draft + Q&A grounded in case evidence).

---

## 4. Security, Auditability & Token Optimization
- **PII & Credential Hygiene**: API keys managed via environment variables; dataset identifiers pseudonymized; no raw credentials in logs or prompts.
- **Immutable Audit Trail**: Every scored transaction and generated investigation brief records `model_version`, `prompt_version`, `evidence_hash`, and `retrieved_doc_ids`.
- **Token Budget Optimization**: Send only compact top-$k$ SHAP attributions ($k \le 10$), summarized 2-hop subgraph stats, and top-$3$–$5$ retrieved typology chunks rather than raw 400-column rows.
