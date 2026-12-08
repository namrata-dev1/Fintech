# FinSight AI — Dataset Strategy

## 1. Candidate Dataset Evaluation
To validate tabular ML, anomaly detection, NetworkX graph discovery, and SHAP explainability without unnecessary complexity or synthetic over-simplification, four widely studied public datasets were evaluated:

| Dataset | Approx. Rows | Feature Space | Fraud / Illicit Rate | Graph / Entity Richness | Key Assessment & Risks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **IEEE-CIS Fraud Detection** (Vesta / Kaggle) | ~590,540 (train) | 400+ (`Transaction` + `Identity` tables, `TransactionDT`) | ~3.5% | **High**: Cards (`card1`–`card6`), addresses (`addr1`–`addr2`), emails (`P_emaildomain`, `R_emaildomain`), `DeviceInfo`, `DeviceType`, `id_*` | Real-world e-commerce transactions; high missingness & anonymized V-features require disciplined preprocessing and leakage control. |
| **IBM Transactions for AML** (`HI-Small` / `LI-Small`) | ~5M (`HI-Small`) to ~7M (`LI-Small`) | 11 core columns (`Timestamp`, `From Bank`/`Account`, `To Bank`/`Account.1`, `Amount`, currency, format) | ~0.10% (`HI`) / ~0.05% (`LI`) | **Very High**: Explicit directed bank-account transfer graph with simulated laundering cycles (placement, layering, integration) | Ideal for multi-hop cycle/fan-in/fan-out NetworkX validation; `HI-Small` fits single-machine chronological windowing. |
| **PaySim** (Mobile Money) | ~6,362,620 | 11 columns (`step`, `type`, `amount`, `nameOrig`, `nameDest`, balances) | ~0.13% | **Moderate**: Directed `nameOrig` -> `nameDest` transfer graph | **High Leakage Risk**: Simulation mechanics tie fraud closely to `oldbalance*`/`newbalance*` discrepancies and transaction cancellation artifacts. |
| **ULB Credit Card Fraud** | ~284,807 | 30 columns (PCA `V1`–`V28`, `Time`, `Amount`) | ~0.17% | **None**: No user, card, merchant, or device identifiers | Unsuitable for NetworkX graph discovery or semantic SHAP/RAG investigation narratives due to opaque PCA components. |

---

## 2. Selected Datasets & Rationale

### Primary Dataset: IEEE-CIS Fraud Detection
- **Role**: Primary benchmark for Modules 1–5 (SQL analytics, tabular ML + anomaly detection, bipartite entity-link NetworkX graphs, TreeSHAP, and RAG case investigation).
- **Why**: Contains authentic e-commerce complexity (missing data, mixed categorical/numerical signals, temporal ordering via `TransactionDT`, and multi-entity identifiers across cards, addresses, email domains, and devices) while remaining tractable on a single workstation.
- **Note on Test Split**: The Kaggle test file omits `isFraud` labels; therefore, all supervised evaluation will partition the labeled training dataset (~590,540 rows) into strict chronological `train`, `validation`, and `holdout-test` splits.

### Secondary Dataset: IBM AML (`HI-Small`, chronologically scoped)
- **Role**: Secondary validation benchmark specifically for **Module 3 (NetworkX directed laundering-ring discovery)** and cross-domain generalization under extreme imbalance (~0.10% illicit rate).
- **Why**: Unlike PaySim's balance-overwrite artifacts, IBM AML provides explicit multi-bank, multi-account directed fund flows designed around realistic money-laundering topologies (scatter-gather, cycles, bipartite layering). To respect single-machine compute budgets without unnecessary distributed infrastructure, a contiguous chronological slice (e.g., first $N$ days/weeks preserving complete temporal ordering) will be ingested for graph-motif experiments.

---

## 3. Canonical PostgreSQL Data Mapping
Raw dataset schemas will be normalized into a shared canonical analytical model in PostgreSQL (`raw_*` staging -> `core_*` normalized views/tables):

1. `transactions`: `tx_id`, `dataset_source`, `raw_tx_id`, `event_time_sec` (canonical monotonic ordering key in seconds: exact `TransactionDT` for IEEE-CIS; UTC epoch seconds for IBM AML), `event_ts` (nullable `TIMESTAMPTZ`: populated for IBM AML calendar timestamps, strictly `NULL` for IEEE-CIS relative `TransactionDT`), `time_semantics` (`'relative_seconds'` vs `'calendar_timestamp'`), `amount`, `currency`, `channel_or_type`, `src_entity_id`, `dst_entity_id`, `device_sig`, `split_name`, `feature_payload` (JSONB for dataset-specific attributes), `is_fraud` (ground-truth label, strictly isolated from serving/RAG inputs).
2. `entities`: `entity_id`, `dataset_source`, `entity_key`, `entity_type` (`card`, `account`, `email_domain`, `device`, `address`, `merchant_or_channel`), `first_seen_time_sec`, `metadata` (JSONB).
3. `graph_edges`: `edge_id`, `dataset_source`, `src_entity_id`, `dst_entity_id`, `tx_id`, `edge_type`, `weight_amount`, `event_time_sec`, `split_name`.
4. `model_predictions`: `pred_id`, `tx_id`, `model_version`, `fraud_prob`, `anomaly_score`, `hybrid_score`, `risk_tier`, `scored_at`.
5. `shap_explanations`: `tx_id`, `model_version`, `base_value`, `top_features` (JSONB array of `{feature, value, shap_value}`).
6. `investigation_cases`: `case_id`, `tx_id`, `subgraph_summary` (JSONB), `rag_citations` (JSONB), `generated_brief`, `status`, `created_at`.

---

## 4. Data Leakage Prevention Protocol (Mandatory Controls)
Preventing temporal, target, and graph leakage is a core design invariant:

1. **Strict Chronological Splitting**:
   - All splits are ordered by `event_ts` (`TransactionDT` in IEEE-CIS; `Timestamp` in IBM AML): e.g., earliest 60% `train`, next 20% `validation`, final 20% `test`.
   - **Zero random splitting** or stratified k-fold across time.
   - An optional **purge/embargo buffer** between train/val/test boundaries prevents overlapping delayed-label or velocity-window bleed.
2. **Causal Time-Windowed Graph Construction**:
   - For any transaction at timestamp $t$, NetworkX graphs and topological features (degree, weighted velocity, PageRank, clustering, component size) are computed **exclusively from edges with timestamp $\tau \in [t - W, t)$** (trailing sliding or expanding window strictly prior to $t$).
   - Historical entity fraud rates (if used as a feature) must incorporate a **label-maturation lag** $\Delta_{\text{lag}}$ (only counting frauds confirmed strictly prior to $t - \Delta_{\text{lag}}$) and must never read future labels.
3. **Fit-on-Train-Only Preprocessing**:
   - Imputers, scalers, frequency encoders, out-of-fold target encoders, PCA/anomaly detectors, and probability calibrators (Isotonic/Platt) are fit **only on the `train` (or `validation` for calibration) partition**, then transformed onto subsequent splits.
4. **Proxy & Artifact Audits**:
   - Audit engineered entity keys (such as composite `card + addr` user IDs in IEEE-CIS) so entity-level aggregations do not leak future counts or future missingness distributions.
   - Explicitly exclude post-transaction fields or simulation artifacts (if PaySim were ever explored, `newbalanceOrig`/`newbalanceDest` and `isFlaggedFraud` would be flagged/audited).
   - Remove ground-truth `is_fraud` from all feature tables and RAG retrieval payloads before inference or investigation generation.

---

## 5. RAG Knowledge Base Corpus Strategy
The RAG assistant (Module 5) retrieves unstructured domain knowledge—never raw ground-truth labels—from a curated, versioned corpus:
1. **Regulatory Typology Guides**: Public AML & payment fraud red-flag taxonomies (FATF laundering indicators, FinCEN advisory patterns, card-not-present / account-takeover playbooks).
2. **Graph Motif Playbooks**: Structured definitions of topological fraud patterns (smurfing/fan-in, mule scatter/fan-out, round-tripping cycles, shared-device rings) mapped to NetworkX metrics.
3. **Investigation SOPs & SAR Templates**: Standard compliance checklists, escalation thresholds, and Suspicious Activity Report narrative structure guidelines.
4. **Anonymized Exemplar Cases**: Synthetic/curated case templates generated strictly from *training-split* patterns without exposing validation/test records.
