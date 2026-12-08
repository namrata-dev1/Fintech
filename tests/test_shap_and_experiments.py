"""Tests for TreeSHAP preparation and end-to-end Phase 3 experiments (E1-E6)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from finsight.config import Phase3Config, PreprocessConfig
from finsight.experiments.runner import run_phase3_experiments
from finsight.explain.shap_prep import TreeShapAnalyzer, extract_model_feature_importance
from finsight.models.supervised import fit_supervised_model


def test_treeshap_audit_and_local_explanation() -> None:
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "amount": rng.normal(0, 1, size=120),
            "gx_src_out_degree": rng.normal(0, 1, size=120),
            "gx_reverse_edge_prior": rng.integers(0, 2, size=120).astype(float),
        }
    )
    y = ((X["amount"] + 1.5 * X["gx_src_out_degree"] + X["gx_reverse_edge_prior"]) > 1.0).astype(np.int32)
    xgb_model = fit_supervised_model("xgboost", X, y, random_state=7, params={"n_estimators": 30})

    imp = extract_model_feature_importance(xgb_model, list(X.columns), top_k=3)
    assert len(imp) == 3
    assert {row["feature_group"] for row in imp} == {"tabular", "graph"}

    analyzer = TreeShapAnalyzer(xgb_model, list(X.columns))
    audit = analyzer.audit_global(X.iloc[:30], top_k=3)
    assert audit.additivity_passed is True
    assert abs((audit.graph_attribution_share + audit.tabular_attribution_share) - 1.0) < 1e-4

    local = analyzer.explain_row(X.iloc[[0]], top_k=3)
    assert len(local["top_features"]) == 3
    assert "base_value" in local


def test_end_to_end_phase3_experiments_ieee_and_ibm(
    ieee_sample_paths: tuple[Path, Path],
    ibm_sample_path: Path,
    tmp_path: Path,
) -> None:
    ieee_tx, ieee_id = ieee_sample_paths
    artifacts = tmp_path / "artifacts_phase3"
    db_path = tmp_path / "phase3_test.db"

    cfg_ieee = Phase3Config(
        dataset_source="ieee_cis",
        transaction_csv=ieee_tx,
        identity_csv=ieee_id,
        artifacts_dir=artifacts,
        db_url=f"sqlite:///{db_path}",
        bootstrap_resamples=50,
        shap_sample_size=25,
        preprocess=PreprocessConfig(max_numeric_features=10, max_categorical_features=5),
    )
    res_ieee = run_phase3_experiments(cfg_ieee, persist_artifacts=True, load_db=True)
    assert res_ieee.leakage_passed is True
    assert (res_ieee.run_dir / "metrics_summary.json").exists()
    assert (res_ieee.run_dir / "feature_importance_and_shap.json").exists()
    assert (res_ieee.run_dir / "models" / "E4_tabular_plus_graph_xgboost.joblib").exists()
    assert res_ieee.metrics_summary["experiments"]["E6_shap_audit"]["additivity_passed"] is True
    assert res_ieee.metrics_summary["e7_status"] == "deferred_to_phase_4_genai_rag"

    loaded_metrics = json.loads((res_ieee.run_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    for key in (
        "E1_sql_rules",
        "E2a_logreg",
        "E2b_random_forest",
        "E2c_xgboost",
        "E3a_isolation_forest",
        "E3b_lof",
        "E3b_pca",
        "E4_tabular_plus_graph_xgboost",
        "E5_hybrid_fusion",
        "E6_shap_audit",
    ):
        assert key in loaded_metrics["experiments"]

    cfg_ibm = Phase3Config(
        dataset_source="ibm_aml",
        transaction_csv=ibm_sample_path,
        artifacts_dir=artifacts,
        db_url=f"sqlite:///{db_path}",
        bootstrap_resamples=50,
        shap_sample_size=25,
    )
    res_ibm = run_phase3_experiments(cfg_ibm, persist_artifacts=True, load_db=True)
    assert res_ibm.leakage_passed is True
    assert res_ibm.dataset_source == "ibm_aml"
