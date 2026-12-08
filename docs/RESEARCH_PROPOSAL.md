# FinSight AI — Research Proposal

## 1. Title
**Bridging Structural Detection and Auditable Compliance: A Leakage-Free Hybrid Tabular-Graph, SHAP-Explainable, and Grounded RAG Framework for Financial Fraud Investigation**

---

## 2. Abstract
Financial fraud detection systems routinely optimize isolated transaction-level classification metrics while neglecting two realities of operational financial crime: (1) fraudulent activity frequently manifests through coordinated relational networks rather than single anomalous rows, and (2) compliance analysts require faithful, auditable explanations to resolve alerts quickly. FinSight AI proposes a unified research and engineering framework that combines time-windowed NetworkX graph topology features with gradient-boosted decision trees (XGBoost) and unsupervised anomaly detectors (Scikit-learn), attributes predictions via TreeSHAP, and translates structured mathematical and relational evidence into hallucination-constrained investigation briefs using Retrieval-Augmented Generation (RAG). Crucially, the framework enforces strict chronological data and graph isolation to eliminate temporal leakage common in benchmark evaluations.

---

## 3. Background & Literature Context
- **Tabular Fraud Models**: Gradient-boosted trees (XGBoost, LightGBM) remain strong baselines on heterogeneous tabular payment logs due to native missing-value handling and interaction modeling. However, standalone row-level models miss multi-hop entity sharing (shared devices, emails, beneficiary accounts) and degrade when fraudsters adapt tactics (concept drift).
- **Unsupervised Anomaly Detection**: Algorithms such as Isolation Forest and density/distance detectors identify out-of-distribution behaviors without relying on delayed fraud labels, making them valuable complements for zero-day patterns.
- **Graph Analytics for Financial Crime**: Fraud rings, mule chains, and money-laundering cycles exhibit distinctive topological signatures (high out-degree fan-out, dense bipartite device/card overlap, cyclical transfers, elevated PageRank/betweenness). Lightweight in-memory graph engines such as NetworkX allow transparent, interpretable motif extraction without opaque deep GNN overhead.
- **Explainable AI & GenAI Copilots**: TreeSHAP provides exact, locally additive Shapley attributions for tree ensembles. Meanwhile, LLMs paired with RAG can synthesize internal case history and regulatory typologies (e.g., FinCEN/FATF red flags) into analyst briefs—provided the LLM is tightly grounded to verified outputs.

---

## 4. Identified Research Gaps

### Gap 1: The Detection-to-Investigation Explainability Disconnect
SHAP outputs a vector of scalar feature attributions, which compliance analysts struggle to map onto relational fraud rings or regulatory typologies. Conversely, feeding raw transaction tables directly into an LLM yields ungrounded narratives, arithmetic errors, or hallucinated risk factors. **There is a need for a deterministic evidence-to-narrative contract** that binds exact SHAP contributions, SQL aggregates, and NetworkX subgraph structures to RAG generation.

### Gap 2: Pervasive Temporal & Graph Leakage in Offline Fraud Benchmarks
Academic and practitioner pipelines frequently apply random $k$-fold cross-validation or compute entity-level graph features (degree, centrality, historical fraud rate) across the entire dataset prior to splitting. This leaks future transactions, future fraud labels, and future entity links into historical training/validation folds—artificially inflating PR-AUC and misrepresenting production generalization.

### Gap 3: Uncalibrated Fusion of Supervised & Unsupervised Signals Under Concept Drift
Supervised XGBoost models excel on known fraud signatures but suffer recall decay under adversarial drift, while unsupervised anomaly detectors suffer high false-positive rates when used alone. Systematic, leakage-free ablation of calibrated hybrid fusion paired with time-lagged graph features remains under-explored under strict alert-capacity budgets.

### Gap 4: Metric Misalignment with Operational Investigation Utility
Standard fraud studies emphasize accuracy or ROC-AUC, which mask false-positive volume under $0.1\%$–$3.5\%$ prevalence. Operational units require capacity-constrained metrics (**PR-AUC**, **Recall@Fixed-FPR**, **Precision@K**, **Expected Financial Loss**) alongside **RAG Grounding Faithfulness** (whether generated investigation briefs preserve exact model attributions).

---

## 5. Research Questions & Testable Hypotheses

| ID | Research Question | Testable Hypothesis |
| :--- | :--- | :--- |
| **RQ1** | Do strictly causal, time-windowed NetworkX structural features improve fraud detection over tabular-only baselines? | **H1**: Adding out-of-time NetworkX entity-graph features increases PR-AUC and Recall@1%FPR over tabular XGBoost without inflating false-positive cost. |
| **RQ2** | Does combining supervised XGBoost with unsupervised anomaly scores improve robustness on future temporal holdout windows? | **H2**: Calibrated score fusion (XGBoost + Isolation Forest anomaly features) improves recall on shifted/unseen fraud cohorts compared to standalone models. |
| **RQ3** | How severely does naive full-graph or random-split evaluation overestimate model performance? | **H3**: Comparing naive random/full-graph splits against strict chronological rolling-window splits will expose measurable metric inflation, quantifying the impact of leakage control. |
| **RQ4** | Can a structured JSON Evidence Contract (SHAP + SQL + NetworkX) constrain a RAG assistant to produce faithful, auditable case briefs? | **H4**: Structured evidence grounding reduces unsupported/hallucinated numeric claims compared to unstructured prompt generation while maintaining high typology relevance. |

---

## 6. Proposed Methodology (High-Level)
1. **Leakage-Free Temporal Feature & Graph Pipeline**: Partition datasets strictly by event timestamp into train, validation, and out-of-time test windows. Construct entity-transaction graphs incrementally or over trailing windows $[t - W, t)$ so no edge or label at $\ge t$ influences features at $t$.
2. **Multi-Paradigm Modeling & Calibration**: Train SQL/rule heuristics, linear/tree baselines, unsupervised anomaly detectors, and graph-augmented XGBoost models; calibrate probabilities on the temporal validation slice.
3. **Structured XAI Serialization**: Extract top-$k$ local TreeSHAP attributions and 1-to-2 hop NetworkX suspect subgraphs into a validated JSON schema.
4. **Grounded RAG Investigation Synthesis**: Retrieve matching regulatory/internal fraud typologies from a curated knowledge base and prompt the LLM exclusively with the verified JSON evidence + retrieved passages, enforcing inline citation tags.

---

## 7. Expected Contributions
1. A reproducible, **leakage-audited benchmark protocol** for multi-entity tabular + graph fraud detection.
2. Empirical ablation quantifying the value of **interpretable NetworkX motifs** and **hybrid anomaly fusion** under realistic alert-queue constraints.
3. A **JSON Evidence Contract architecture** bridging SHAP + NetworkX outputs with RAG-based SAR/investigation drafting, evaluated on mathematical faithfulness and hallucination prevention.
