# FinSight AI — Phase 3 ML, Anomaly Detection & Graph Intelligence

## 1. Implemented Capabilities
Phase 3 implements supervised fraud models, unsupervised anomaly baselines, strictly causal `[t - W, t)` NetworkX graph intelligence, validation calibration, comprehensive imbalanced evaluation, reproducible experiment tracking (`E1`–`E6`), and TreeSHAP explainability preparation—without starting GenAI/RAG (`E7`) or React UI.

### Key Modules
- **Causal Graph Intelligence** (`src/finsight/graph/temporal_graph.py`):
  - `CausalGraphFeatureExtractor`: Incremental sliding-window NetworkX graph maintaining edges strictly in `[t - W, t)`. Transactions grouped at identical timestamp `t` query the graph before any `t` edges are inserted, preventing same-timestamp and future-edge leakage.
  - `extract_causal_ego_subgraph`: Extracts 1-to-2 hop ego neighborhoods (`[as_of - W, as_of)`) with directed cycle, fan-in, fan-out, and dense-component flags.
- **Supervised & Calibration** (`src/finsight/models/supervised.py`):
  - `logreg`, `random_forest`, and `xgboost` (`tree_method="hist"`, `scale_pos_weight` imbalance handling).
  - `ValidationCalibrator` (`isotonic`, `platt`, `none`) and `select_validation_threshold` (F2-maximizing) fit strictly on `val`.
- **Unsupervised Anomaly & Hybrid Fusion** (`src/finsight/models/anomaly.py`):
  - `UnsupervisedAnomalyDetector` (`isolation_forest`, `lof`, `pca_recon`) fit purely on unlabeled `X_train` with `[0, 1]` min-max scaling fit on train scores.
  - `HybridScoreFusion` combining calibrated `E4` probability + `E3a` Isolation Forest anomaly score via validation-fit logistic meta-learner.
- **Evaluation & Explainability Prep** (`src/finsight/models/evaluation.py`, `src/finsight/explain/shap_prep.py`):
  - Computes `PR-AUC`, `ROC-AUC`, `Recall@Fixed-FPR` (`0.5%`, `1%`, `2%`, `5%`), `Precision@K`, `F1`/`F2`, `Brier`, `ECE`, operational cost matrix, and stratified bootstrap 95% CIs.
  - `TreeShapAnalyzer` verifies SHAP additivity ($\phi_0 + \sum \phi_j = \text{margin}$), measures graph vs. tabular attribution share, and builds top-$k$ local JSON attribution payloads for Phase 4 RAG.
- **Reproducible Experiment Runner** (`src/finsight/experiments/runner.py`, `scripts/run_phase3_experiments.py`):
  - Executes `E1`–`E6` strictly per isolated `dataset_source` (`configs/phase3_ieee_cis.yaml`, `configs/phase3_ibm_aml.yaml`), saving `config.json`, `metrics_summary.json`, `feature_importance_and_shap.json`, and `models/*.joblib`.
  - `E7` (RAG Investigation Grounding Ablation) is deferred to Phase 4.

---

## 2. Observed Dev-Sample Benchmark Results (1,200 Synthetic Rows Each)
> [!NOTE]
> The metrics below were observed on the small 1,200-row synthetic development fixtures (`720` train / `240` val / `240` test). Because the test slice contains only `6` fraud rows (`ieee_cis`) and `1` laundering row (`ibm_aml`), variance on small samples is high; full-scale benchmark conclusions require running the same configs against the full IEEE-CIS and IBM AML CSVs.

### IEEE-CIS Dev Sample (`run_id: ieee_cis_eef5b98bfdf38da1`)
- `E1_sql_rules` (Test): Precision `0.1053`, Recall `0.3333`, FPR `0.0727`
- `E2a_logreg` (Test): PR-AUC `0.0253`, ROC-AUC `0.4594`, Brier `0.0301`, ECE `0.0299`
- `E2b_random_forest` (Test): PR-AUC `0.0285`, ROC-AUC `0.5634`, F2 `0.1256`, Brier `0.0246`, ECE `0.0143`
- `E2c_xgboost` (Test): PR-AUC `0.0315`, ROC-AUC `0.5791`, F2 `0.1478`, Brier `0.0285`, ECE `0.0183`
- `E3a_isolation_forest` (Test): PR-AUC `0.0270`, ROC-AUC `0.4900`
- `E3b_lof` / `E3b_pca` (Test): PR-AUC `0.0625` / `0.0710`, ROC-AUC `0.5905` / `0.7137`
- `E4_tabular_plus_graph_xgboost` (Test): PR-AUC `0.0287`, ROC-AUC `0.5577`, F2 `0.1282`, Brier `0.0254`, ECE `0.0187`
- `E5_hybrid_fusion` (Test): PR-AUC `0.0269`, ROC-AUC `0.4879`, Brier `0.0248`, ECE `0.0176`
- `E6_shap_audit`: `additivity_passed = true` (`max_additivity_error = 3e-06`), `graph_attribution_share = 0.2200`, `tabular_attribution_share = 0.7800`

### IBM AML Dev Sample (`run_id: ibm_aml_4888c1102e597b9f`)
- `E1_sql_rules` (Test): Precision `0.0000`, Recall `0.0000`, FPR `0.0795`
- `E2a_logreg` (Test): PR-AUC `0.0059`, ROC-AUC `0.6464`, F2 `0.0287`, Brier `0.0042`, ECE `0.0040`
- `E2b_random_forest` (Test): PR-AUC `0.0042`, ROC-AUC `0.4038`, Brier `0.0046`, ECE `0.0052`
- `E2c_xgboost` (Test): PR-AUC `0.0169`, ROC-AUC `0.8787`, F2 `0.0794`, Brier `0.0042`, ECE `0.0048`
- `E3a_isolation_forest` / `E3b_lof` / `E3b_pca` (Test): PR-AUC `0.0061` / `0.0052` / `0.0048`
- `E4_tabular_plus_graph_xgboost` (Test): PR-AUC `0.0082`, ROC-AUC `0.7259`, Brier `0.0044`, ECE `0.0035`
- `E5_hybrid_fusion` (Test): PR-AUC `0.0130`, ROC-AUC `0.6820`, F2 `0.0521`, Brier `0.0042`, ECE `0.0041`
- `E6_shap_audit`: `additivity_passed = true` (`max_additivity_error = 4e-06`), `graph_attribution_share = 0.5620`, `tabular_attribution_share = 0.4380`
