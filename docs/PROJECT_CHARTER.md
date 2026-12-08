# FinSight AI — Project Charter

## 1. Executive Summary
**FinSight AI** is a research-grade, industry-oriented financial fraud detection and investigation platform. It unifies transaction analytics, supervised and unsupervised machine learning, graph-based fraud network discovery, post-hoc explainability, and retrieval-augmented generative AI (RAG) into a single auditable analyst workflow.

Modern financial crime spans coordinated mule rings, synthetic identities, and rapidly mutating attack vectors. Point-in-time tabular classifiers flag isolated anomalies but leave compliance analysts with high false-positive queues and opaque risk scores. FinSight AI bridges the gap between automated risk scoring and human investigation by pairing calibrated fraud models and structural NetworkX graph intelligence with SHAP attributions and a grounded RAG investigation copilot.

---

## 2. Problem Statement
Financial institutions and fintech platforms face three compounding operational bottlenecks:
1. **Siloed Detection & Investigation**: Fraud detection models output scalar probabilities without relational context, forcing analysts to manually query SQL tables and stitch together entity links before triaging an alert.
2. **High False-Positive Fatigue**: Under extreme class imbalance (typically $0.1\%$–$3.5\%$ fraud rates), unconstrained classifiers overwhelm compliance queues, delaying action on true high-loss fraud rings.
3. **Opaque Risk Explanations & Compliance Friction**: Regulatory reviews and Suspicious Activity Report (SAR) workflows require auditable justifications. Generic black-box scores—or ungrounded LLM summaries—introduce compliance and hallucination risk.

---

## 3. Core Modules & Technology Stack
FinSight AI is scoped around five integrated modules built on a focused, production-representative stack without unnecessary infrastructure overhead:

| Module | Core Capability | Primary Stack |
| :--- | :--- | :--- |
| **1. Financial Transaction Analytics** | KPI monitoring, velocity aggregations, cohort/channel slicing, alert queue triage | PostgreSQL, SQL, Pandas, React |
| **2. ML Fraud & Anomaly Detection** | Calibrated supervised classification + unsupervised anomaly scoring under drift | Python, Scikit-learn, XGBoost |
| **3. Graph-Based Fraud Network Discovery** | Bipartite/entity-link topology, mule-ring & cycle motifs, time-windowed graph features | NetworkX, Python, PostgreSQL |
| **4. Explainable AI (XAI)** | Local & global feature attributions, explanation stability & fidelity checks | SHAP (TreeSHAP), Python |
| **5. GenAI Investigation Assistant (RAG)** | Grounded case briefs, typology retrieval, auditable SAR draft synthesis | LLM APIs, RAG (pgvector/Python), SQL |

---

## 4. Target Roles & Ownership Matrix
The platform is designed as a multi-disciplinary portfolio and operational blueprint across four core roles:

- **Data Analyst**: Defines transaction KPIs, SQL cohort queries, fraud typology slicing, alert queue metrics (Precision@K, loss exposure), and investigation dashboard views.
- **Data Scientist**: Designs leakage-free temporal validation splits, feature engineering, class-imbalance calibration, ablation studies, and statistical error analysis.
- **AI/ML Engineer**: Builds reproducible training/scoring pipelines, time-windowed NetworkX feature extractors, SHAP attribution serialization, PostgreSQL persistence, and APIs.
- **GenAI Engineer**: Designs the RAG corpus, retrieval pipeline, strict JSON evidence contracts (binding SHAP + SQL + NetworkX outputs to LLM prompts), hallucination guardrails, and evaluation rubrics.

---

## 5. Project Scope & Phase 1 Boundaries
### In Scope (Full Platform Lifecycle)
- End-to-end offline research pipeline using real/benchmark public fraud datasets with strict temporal leakage prevention.
- PostgreSQL-backed analytical and operational schema serving a React investigation workbench.
- Controlled experimental benchmarking across tabular, anomaly, graph-augmented, and RAG-assisted workflows.

### Out of Scope (Explicit Constraints)
- **No Phase 1 Application Code**: Phase 1 delivers architecture, research framing, dataset strategy, experimental design, and roadmap documentation only.
- **No Unnecessary Complexity**: No distributed big-data clusters (Spark/Kafka), deep GNN training clusters, or multi-cloud microservice meshes; single-node Python + PostgreSQL + React keeps the architecture verifiable, reproducible, and fast to iterate.
- **No Fabricated Results**: All performance metrics, ablations, and RAG evaluation scores will be empirically measured and reported only after implementation and execution in later phases.

---

## 6. Success Criteria & Governance
1. **Leakage-Free Rigor**: Zero future-to-past data or graph edge leakage verified via automated temporal split assertions.
2. **Measurable Incremental Value**: Graph features and hybrid anomaly signals demonstrate statistically grounded uplift over tabular baselines on imbalanced operational metrics (PR-AUC, Recall@Fixed-FPR).
3. **Grounded Explainability**: Every GenAI-generated investigation narrative cites verifiable SHAP attributions, SQL transaction facts, and NetworkX structural metrics without ungrounded numeric claims.
4. **Reproducibility**: All experiments are config-driven, seed-controlled, and versioned alongside exact dataset splits.
