# FinSight AI — Experimental Design

## 1. Experimental Philosophy & Integrity Rules
- **Reproducibility**: Every experiment is driven by declarative YAML/JSON configs with fixed random seeds, deterministic SQL/Pandas sorting (`event_ts`, `tx_id`), and logged artifact manifests (split boundaries, feature list, hyperparameters, model hash).
- **Zero Fabrication Policy**: This document defines the **experimental protocol, baselines, ablations, and target evaluation criteria**. No numerical results exist in Phase 1; all observed metrics will be populated strictly from executed Phase 2–4 runs.

---

## 2. Temporal Validation & Splitting Protocol
To reflect production deployment and address Research Question 3 (RQ3), all primary experiments use **chronological partitioning**:

1. **Primary Holdout Split**:
   - `Train` (oldest 60% by `event_ts`): Model fitting, anomaly detector fitting, scaler/encoder fitting.
   - `Validation` (middle 20% by `event_ts`): Hyperparameter tuning, feature selection, probability calibration (Platt / Isotonic), and operating threshold selection.
   - `Test` (newest 20% by `event_ts`): Locked final evaluation (run once per finalized model configuration to prevent test-set overfitting).
2. **Rolling-Origin Temporal Cross-Validation (for Variance & Drift Analysis)**:
   - Expanding-window temporal folds ($F_1, F_2, F_3$) over the pre-test period to measure performance stability under concept drift.
3. **Leakage Audit Experiment (Diagnostic)**:
   - Controlled comparison against a naive random split + full-dataset NetworkX graph (`E_naive` vs. `E4`) solely to quantify how severely standard leakage inflates offline metrics (testing H3).

---

## 3. Experimental Matrix & Ablation Studies

| Exp ID | Configuration | Purpose / Hypothesis Tested |
| :--- | :--- | :--- |
| **E1** | **SQL / Rule-Based Baseline** | Deterministic velocity & amount thresholds (e.g., high amount + rapid repeat entity frequency). Establishes operational floor. |
| **E2a** | **Tabular Logistic Regression** | Linear baseline with standard scaling + one-hot/frequency encoding (fit on Train). |
| **E2b** | **Tabular Random Forest** | Non-linear bagging baseline on tabular features. |
| **E2c** | **Tabular XGBoost** | Strong supervised GBDT baseline on raw + time-windowed tabular aggregations. |
| **E3a** | **Isolation Forest (Unsupervised)** | Standalone anomaly baseline trained on `Train` (or unlabeled `Train` slice) to assess zero-label detection capability. |
| **E3b** | **Local Outlier Factor / PCA Reconstruction** | Secondary unsupervised anomaly comparator to validate anomaly signal robustness. |
| **E4** | **Tabular + NetworkX Graph Features + XGBoost** | Adds strictly causal trailing-window NetworkX features (degree, weighted velocity, PageRank, ego clustering, connected component size, 2-hop shared-entity count). Tests **H1**. |
| **E5** | **Calibrated Hybrid Fusion (XGBoost + Anomaly Score)** | Integrates calibrated E4 supervised probability with E3a anomaly score (feature stacking or rank/meta-fusion on Validation). Tests **H2**. |
| **E6** | **SHAP Explainability Audit** | Runs TreeSHAP on E4/E5 predictions; evaluates fidelity, stability across temporal windows, and feature-group attribution share (tabular vs. graph). |
| **E7** | **RAG Investigation Grounding Ablation** | Compares *Unconstrained Prompting* (raw row -> LLM) vs. *Structured Evidence Contract* (SHAP + SQL + NetworkX JSON + retrieved typology docs -> LLM). Tests **H4**. |

---

## 4. Evaluation Metrics Suite

### 4.1 Classification & Imbalance Metrics (Modules 2 & 3)
- **PR-AUC (Average Precision)**: Primary ranking metric under severe class imbalance ($0.1\%$–$3.5\%$ fraud).
- **ROC-AUC**: Secondary threshold-independent ranking metric (reported alongside PR-AUC, never alone).
- **Recall @ Fixed FPR** ($\text{FPR} \in \{0.5\%, 1.0\%, 2.0\%\}$): Measures fraud capture at strict false-positive tolerances.
- **Precision @ K** ($K \in \{50, 100, 500\}$ alerts per time window): Directly models daily compliance analyst review capacity.
- **F2-Score & F1-Score** at validation-calibrated operating threshold.
- **Calibration Error**: **Brier Score** and **Expected Calibration Error (ECE)** before and after Validation calibration.
- **Expected Financial Cost / Net Savings**: Cost-weighted utility $\text{Cost} = c_{\text{FP}} \cdot \text{FP} + \sum_{i \in \text{FN}} \text{Amount}_i$ (or parameterized investigation cost vs. fraud loss avoided).

### 4.2 Explainability Metrics (Module 4 — TreeSHAP)
- **Additivity Check**: Verify $\phi_0 + \sum_j \phi_j = f(x)$ within floating-point tolerance ($< 10^{-5}$).
- **Deletion / Perturbation Faithfulness**: Measure drop in predicted fraud score when top-$k$ SHAP-attributed features are masked/perturbed toward baseline medians compared to random feature masking.
- **Attribution Stability**: Rank correlation (Spearman $\rho$ / Jaccard@5) of top global and local SHAP features across temporal validation slices.

### 4.3 GenAI RAG Evaluation Metrics (Module 5)
Evaluated on a stratified sample of flagged high-risk alerts (e.g., True Positives, Borderline Alerts, and False Positives) without ground-truth label leakage:
- **Numeric & Entity Grounding Rate**: Percentage of numeric values, entity IDs, and graph statistics in the generated brief that trace deterministically to the input JSON Evidence Contract.
- **Hallucination / Unsupported Claim Rate**: Percentage of factual claims not supported by the Evidence Contract or retrieved RAG chunks.
- **Typology Retrieval Precision@K**: Relevance of retrieved FinCEN/FATF/SOP passages to the actual SHAP + NetworkX pattern.
- **SAR Brief Completeness Rubric**: Structured checklist coverage (Who, What, Graph Links, Risk Drivers, Recommended Action).
- **Token Usage & Latency**: Average prompt/completion tokens and end-to-end p50/p95 generation latency per dossier.

---

## 5. Statistical Rigor & Error Analysis Protocol
1. **Confidence Intervals**: Compute 1,000-sample stratified bootstrap 95% confidence intervals on `Test` PR-AUC and Recall@1%FPR to verify whether E4/E5 gains over E2c are statistically meaningful.
2. **Cohort Error Analysis**: Slice false negatives and false positives by:
   - Transaction amount buckets (micro vs. high-value)
   - Temporal slices (early test vs. late test to inspect drift)
   - Graph connectivity (isolated nodes vs. multi-hop connected components)
3. **Leakage Sanity Checks**: Automated pre-run assertions verifying $\max(\text{train\_ts}) < \min(\text{val\_ts}) < \min(\text{test\_ts})$, zero overlapping `tx_id`s across splits, and zero future timestamps inside any NetworkX subgraph query.
