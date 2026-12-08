"""Reproducible Phase 3 benchmark runner for experiments E1 through E6."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from finsight.analytics.sql_kpis import compute_e1_rule_baseline
from finsight.config import Phase3Config
from finsight.data.ingestion import ingest_dataset
from finsight.db.session import create_db_engine, init_schema, load_canonical_to_db
from finsight.db.tables import model_predictions, shap_explanations
from finsight.etl.preprocess import PreprocessedSplits, TabularPreprocessor
from finsight.etl.splitter import assign_chronological_splits
from finsight.explain.shap_prep import TreeShapAnalyzer, extract_model_feature_importance
from finsight.graph.temporal_graph import GRAPH_FEATURE_COLUMNS, CausalGraphFeatureExtractor
from finsight.models.anomaly import HybridScoreFusion, UnsupervisedAnomalyDetector
from finsight.models.evaluation import bootstrap_metric_ci, evaluate_predictions
from finsight.models.supervised import (
    ValidationCalibrator,
    fit_supervised_model,
    select_validation_threshold,
)
from finsight.validation.leakage import validate_no_leakage
from finsight.validation.quality import validate_data_quality


@dataclass
class Phase3ExperimentResult:
    """Artifacts and structured metrics returned from a Phase 3 experiment run."""

    run_id: str
    dataset_source: str
    run_dir: Path
    metrics_summary: dict[str, Any]
    explainability_summary: dict[str, Any]
    leakage_passed: bool


def _evaluate_supervised_experiment(
    exp_id: str,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    val_amounts: np.ndarray,
    test_amounts: np.ndarray,
    calibration_method: str,
    random_state: int,
    bootstrap_resamples: int,
) -> tuple[dict[str, Any], Any, ValidationCalibrator, np.ndarray, np.ndarray]:
    """Fit on train, calibrate & threshold-tune on val, evaluate once on test."""
    clf = fit_supervised_model(model_name, X_train, y_train, random_state=random_state)  # type: ignore[arg-type]
    raw_val = clf.predict_proba(X_val)[:, 1]
    raw_test = clf.predict_proba(X_test)[:, 1]

    calibrator = ValidationCalibrator(method=calibration_method)  # type: ignore[arg-type]
    calibrator.fit(raw_val, y_val)
    cal_val = calibrator.transform(raw_val)
    cal_test = calibrator.transform(raw_test)

    threshold = select_validation_threshold(y_val, cal_val, beta=2.0)

    val_uncal = evaluate_predictions(y_val, raw_val, threshold=0.5, amounts=val_amounts, is_probability=True)
    val_cal = evaluate_predictions(y_val, cal_val, threshold=threshold, amounts=val_amounts, is_probability=True)
    test_cal = evaluate_predictions(y_test, cal_test, threshold=threshold, amounts=test_amounts, is_probability=True)
    test_pr_ci = bootstrap_metric_ci(
        y_test, cal_test, average_precision_score, n_boot=bootstrap_resamples, seed=random_state
    )

    result = {
        "experiment_id": exp_id,
        "model": model_name,
        "calibration_method": calibration_method,
        "selected_threshold": round(float(threshold), 6),
        "val_uncalibrated_brier": val_uncal.get("brier_score"),
        "val_uncalibrated_ece": val_uncal.get("ece"),
        "val_metrics": val_cal,
        "test_metrics": test_cal,
        "test_pr_auc_95_ci": test_pr_ci,
    }
    return result, clf, calibrator, cal_val, cal_test


def _evaluate_anomaly_experiment(
    exp_id: str,
    method: str,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    val_amounts: np.ndarray,
    test_amounts: np.ndarray,
    random_state: int,
) -> tuple[dict[str, Any], UnsupervisedAnomalyDetector, np.ndarray, np.ndarray]:
    """Fit unsupervised anomaly detector purely on X_train; select threshold on val."""
    det = UnsupervisedAnomalyDetector(method=method, random_state=random_state)  # type: ignore[arg-type]
    det.fit(X_train)
    val_scores = det.score(X_val)
    test_scores = det.score(X_test)

    threshold = select_validation_threshold(y_val, val_scores, beta=2.0)
    val_metrics = evaluate_predictions(
        y_val, val_scores, threshold=threshold, amounts=val_amounts, is_probability=False
    )
    test_metrics = evaluate_predictions(
        y_test, test_scores, threshold=threshold, amounts=test_amounts, is_probability=False
    )

    return (
        {
            "experiment_id": exp_id,
            "model": method,
            "selected_threshold": round(float(threshold), 6),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        det,
        val_scores,
        test_scores,
    )


def _assign_risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "high"
    if prob >= 0.30:
        return "medium"
    return "low"


def run_phase3_experiments(
    config: Phase3Config,
    persist_artifacts: bool = True,
    load_db: bool = False,
    schema_sql_path: Path | None = None,
) -> Phase3ExperimentResult:
    """Execute leakage-audited Phase 3 experiments E1-E6 for a single dataset_source."""
    bundle = ingest_dataset(
        dataset_source=config.dataset_source,
        transaction_csv=config.transaction_csv,
        identity_csv=config.identity_csv,
        max_rows=config.max_rows,
        chunk_size=config.chunk_size,
    )

    tx_split, edges_split, feat_split, split_summary = assign_chronological_splits(
        transactions_df=bundle.transactions,
        edges_df=bundle.graph_edges,
        features_df=bundle.features,
        train_ratio=config.split.train_ratio,
        val_ratio=config.split.val_ratio,
        test_ratio=config.split.test_ratio,
        embargo_sec=config.split.embargo_sec,
    )

    preprocessor = TabularPreprocessor(
        max_numeric_features=config.preprocess.max_numeric_features,
        max_categorical_features=config.preprocess.max_categorical_features,
        downcast_floats=config.preprocess.downcast_floats,
        add_missing_indicators=config.preprocess.add_missing_indicators,
    )
    prep: PreprocessedSplits = preprocessor.fit_transform_splits(feat_split, tx_split)

    validate_data_quality(
        transactions_df=tx_split,
        entities_df=bundle.entities,
        edges_df=edges_split,
        features_df=feat_split,
        raise_on_error=True,
    )
    leakage_report = validate_no_leakage(
        transactions_df=tx_split,
        edges_df=edges_split,
        preprocessed=prep,
        preprocessor=preprocessor,
        embargo_sec=config.split.embargo_sec,
        allow_mixed_datasets=False,
        raise_on_error=True,
    )

    train_mask = (tx_split["split_name"] == "train").to_numpy()
    val_mask = (tx_split["split_name"] == "val").to_numpy()
    test_mask = (tx_split["split_name"] == "test").to_numpy()

    y_train = prep.y_train.to_numpy(dtype=np.int32)
    y_val = prep.y_val.to_numpy(dtype=np.int32)
    y_test = prep.y_test.to_numpy(dtype=np.int32)
    val_amounts = tx_split.loc[val_mask, "amount"].to_numpy(dtype=np.float64)
    test_amounts = tx_split.loc[test_mask, "amount"].to_numpy(dtype=np.float64)

    cfg_hash = config.config_hash()
    run_id = f"{config.dataset_source}_{cfg_hash}"
    run_dir = config.artifacts_dir / config.dataset_source / run_id
    models_dir = run_dir / "models"

    experiments: dict[str, Any] = {}
    saved_models: dict[str, Any] = {"tabular_preprocessor": preprocessor}

    # --- E1: SQL Rule-Based Baseline (via ephemeral/configured SQL engine) ---
    e1_db_url = config.db_url or "sqlite:///:memory:"
    e1_engine = create_db_engine(e1_db_url)
    init_schema(e1_engine, schema_sql_path=schema_sql_path)
    load_canonical_to_db(
        engine=e1_engine,
        entities_df=bundle.entities,
        transactions_df=tx_split,
        edges_df=edges_split,
        replace_dataset_source=config.dataset_source if config.db_url else None,
    )
    experiments["E1_sql_rules"] = {
        "experiment_id": "E1",
        "model": "sql_causal_rule_baseline",
        "val_metrics": compute_e1_rule_baseline(
            e1_engine,
            config.dataset_source,
            split_name="val",
            high_amount_threshold=config.e1_high_amount_threshold,
            velocity_threshold=config.e1_velocity_threshold,
        ),
        "test_metrics": compute_e1_rule_baseline(
            e1_engine,
            config.dataset_source,
            split_name="test",
            high_amount_threshold=config.e1_high_amount_threshold,
            velocity_threshold=config.e1_velocity_threshold,
        ),
    }

    # --- E2a-E2c: Supervised Tabular Baselines ---
    for exp_id, model_name in [
        ("E2a", "logreg"),
        ("E2b", "random_forest"),
        ("E2c", "xgboost"),
    ]:
        res, clf, cal, _, _ = _evaluate_supervised_experiment(
            exp_id=exp_id,
            model_name=model_name,
            X_train=prep.X_train,
            y_train=y_train,
            X_val=prep.X_val,
            y_val=y_val,
            X_test=prep.X_test,
            y_test=y_test,
            val_amounts=val_amounts,
            test_amounts=test_amounts,
            calibration_method=config.calibration_method,
            random_state=config.random_seed,
            bootstrap_resamples=config.bootstrap_resamples,
        )
        experiments[f"{exp_id}_{model_name}"] = res
        saved_models[f"{exp_id}_{model_name}"] = {"model": clf, "calibrator": cal}

    # --- E3a-E3b: Unsupervised Anomaly Baselines ---
    e3a_res, iso_det, val_iso_scores, test_iso_scores = _evaluate_anomaly_experiment(
        exp_id="E3a",
        method="isolation_forest",
        X_train=prep.X_train,
        X_val=prep.X_val,
        y_val=y_val,
        X_test=prep.X_test,
        y_test=y_test,
        val_amounts=val_amounts,
        test_amounts=test_amounts,
        random_state=config.random_seed,
    )
    experiments["E3a_isolation_forest"] = e3a_res
    saved_models["E3a_isolation_forest"] = iso_det

    for exp_id, method in [("E3b_lof", "lof"), ("E3b_pca", "pca_recon")]:
        res_b, det_b, _, _ = _evaluate_anomaly_experiment(
            exp_id=exp_id,
            method=method,
            X_train=prep.X_train,
            X_val=prep.X_val,
            y_val=y_val,
            X_test=prep.X_test,
            y_test=y_test,
            val_amounts=val_amounts,
            test_amounts=test_amounts,
            random_state=config.random_seed,
        )
        experiments[exp_id] = res_b
        saved_models[exp_id] = det_b

    # --- E4: Causal [t - W, t) NetworkX Graph Features + XGBoost ---
    graph_extractor = CausalGraphFeatureExtractor(
        window_sec=config.graph.window_sec,
        pagerank_refresh_batches=config.graph.pagerank_refresh_batches,
    )
    gx_all = graph_extractor.transform(tx_split, edges_split)

    # Fit graph feature scaler strictly on train rows
    gx_scaler = StandardScaler()
    gx_train_scaled = pd.DataFrame(
        gx_scaler.fit_transform(gx_all.loc[train_mask].to_numpy(dtype=np.float64)).astype(np.float32),
        columns=list(GRAPH_FEATURE_COLUMNS),
    )
    gx_val_scaled = pd.DataFrame(
        gx_scaler.transform(gx_all.loc[val_mask].to_numpy(dtype=np.float64)).astype(np.float32),
        columns=list(GRAPH_FEATURE_COLUMNS),
    )
    gx_test_scaled = pd.DataFrame(
        gx_scaler.transform(gx_all.loc[test_mask].to_numpy(dtype=np.float64)).astype(np.float32),
        columns=list(GRAPH_FEATURE_COLUMNS),
    )

    X_train_e4 = pd.concat([prep.X_train.reset_index(drop=True), gx_train_scaled], axis=1)
    X_val_e4 = pd.concat([prep.X_val.reset_index(drop=True), gx_val_scaled], axis=1)
    X_test_e4 = pd.concat([prep.X_test.reset_index(drop=True), gx_test_scaled], axis=1)

    e4_res, e4_clf, e4_cal, e4_val_prob, e4_test_prob = _evaluate_supervised_experiment(
        exp_id="E4",
        model_name="xgboost",
        X_train=X_train_e4,
        y_train=y_train,
        X_val=X_val_e4,
        y_val=y_val,
        X_test=X_test_e4,
        y_test=y_test,
        val_amounts=val_amounts,
        test_amounts=test_amounts,
        calibration_method=config.calibration_method,
        random_state=config.random_seed,
        bootstrap_resamples=config.bootstrap_resamples,
    )
    experiments["E4_tabular_plus_graph_xgboost"] = e4_res
    saved_models["E4_tabular_plus_graph_xgboost"] = {
        "model": e4_clf,
        "calibrator": e4_cal,
        "graph_scaler": gx_scaler,
    }

    # --- E5: Calibrated Hybrid Fusion (E4 XGBoost + E3a Isolation Forest) ---
    fusion = HybridScoreFusion(random_state=config.random_seed).fit(e4_val_prob, val_iso_scores, y_val)
    e5_val_prob = fusion.predict_proba(e4_val_prob, val_iso_scores)
    e5_test_prob = fusion.predict_proba(e4_test_prob, test_iso_scores)
    e5_thresh = select_validation_threshold(y_val, e5_val_prob, beta=2.0)

    experiments["E5_hybrid_fusion"] = {
        "experiment_id": "E5",
        "model": "hybrid_xgboost_plus_isolation_forest",
        "selected_threshold": round(float(e5_thresh), 6),
        "val_metrics": evaluate_predictions(
            y_val, e5_val_prob, threshold=e5_thresh, amounts=val_amounts, is_probability=True
        ),
        "test_metrics": evaluate_predictions(
            y_test, e5_test_prob, threshold=e5_thresh, amounts=test_amounts, is_probability=True
        ),
        "test_pr_auc_95_ci": bootstrap_metric_ci(
            y_test, e5_test_prob, average_precision_score, n_boot=config.bootstrap_resamples, seed=config.random_seed
        ),
    }
    saved_models["E5_hybrid_fusion"] = fusion

    # --- E6: Explainability Preparation (Feature Importance + TreeSHAP) ---
    shap_sample_n = min(config.shap_sample_size, len(X_test_e4))
    # Prioritize highest-scoring test alerts alongside random test rows for balanced audit
    top_order = np.argsort(-e4_test_prob, kind="mergesort")[:shap_sample_n]
    X_shap_sample = X_test_e4.iloc[top_order].reset_index(drop=True)

    shap_analyzer = TreeShapAnalyzer(e4_clf, feature_names=list(X_test_e4.columns))
    shap_audit = shap_analyzer.audit_global(X_shap_sample, top_k=15)

    test_tx_ids = tx_split.loc[test_mask, "tx_id"].reset_index(drop=True)
    top_alert_explanations: list[dict[str, Any]] = []
    for idx_pos in top_order[:5]:
        local_exp = shap_analyzer.explain_row(X_test_e4.iloc[[int(idx_pos)]], top_k=10)
        local_exp["tx_id"] = str(test_tx_ids.iloc[int(idx_pos)])
        local_exp["predicted_prob"] = round(float(e4_test_prob[int(idx_pos)]), 6)
        top_alert_explanations.append(local_exp)

    explainability_summary: dict[str, Any] = {
        "experiment_id": "E6",
        "model": "E4_tabular_plus_graph_xgboost",
        "e2c_tabular_xgb_importance": extract_model_feature_importance(
            saved_models["E2c_xgboost"]["model"], prep.feature_names, top_k=15
        ),
        "e4_graph_xgb_importance": extract_model_feature_importance(
            e4_clf, list(X_test_e4.columns), top_k=15
        ),
        "treeshap_audit": {
            "n_samples": shap_audit.n_samples,
            "base_value": shap_audit.base_value,
            "max_additivity_error": shap_audit.max_additivity_error,
            "additivity_passed": shap_audit.additivity_passed,
            "graph_attribution_share": shap_audit.graph_attribution_share,
            "tabular_attribution_share": shap_audit.tabular_attribution_share,
            "top_global_features": shap_audit.top_global_features,
        },
        "top_alert_local_shap_samples": top_alert_explanations,
    }
    experiments["E6_shap_audit"] = {
        "experiment_id": "E6",
        "additivity_passed": shap_audit.additivity_passed,
        "max_additivity_error": shap_audit.max_additivity_error,
        "graph_attribution_share": shap_audit.graph_attribution_share,
        "tabular_attribution_share": shap_audit.tabular_attribution_share,
    }

    metrics_summary: dict[str, Any] = {
        "run_id": run_id,
        "dataset_source": config.dataset_source,
        "config_hash": cfg_hash,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_summary": split_summary.__dict__,
        "tabular_feature_count": len(prep.feature_names),
        "graph_feature_count": len(GRAPH_FEATURE_COLUMNS),
        "leakage_checks": leakage_report.checks,
        "leakage_passed": leakage_report.passed,
        "e7_status": "deferred_to_phase_4_genai_rag",
        "experiments": experiments,
    }

    if persist_artifacts:
        models_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps(config.model_dump(mode="json"), indent=2), encoding="utf-8"
        )
        (run_dir / "metrics_summary.json").write_text(
            json.dumps(metrics_summary, indent=2), encoding="utf-8"
        )
        (run_dir / "feature_importance_and_shap.json").write_text(
            json.dumps(explainability_summary, indent=2), encoding="utf-8"
        )
        for name, obj in saved_models.items():
            joblib.dump(obj, models_dir / f"{name}.joblib")

    if load_db and config.db_url:
        # Persist E4/E5 test predictions & top SHAP payloads into DB tables
        pred_rows = []
        for i, tx_id in enumerate(test_tx_ids):
            prob = float(e4_test_prob[i])
            pred_rows.append(
                {
                    "pred_id": f"{run_id}:E5:{tx_id}",
                    "dataset_source": config.dataset_source,
                    "tx_id": str(tx_id),
                    "model_version": run_id,
                    "fraud_prob": prob,
                    "anomaly_score": float(test_iso_scores[i]),
                    "hybrid_score": float(e5_test_prob[i]),
                    "risk_tier": _assign_risk_tier(float(e5_test_prob[i])),
                }
            )
        shap_rows = [
            {
                "tx_id": item["tx_id"],
                "model_version": run_id,
                "base_value": item["base_value"],
                "top_features": item["top_features"],
            }
            for item in top_alert_explanations
        ]
        with e1_engine.begin() as conn:
            conn.execute(
                model_predictions.delete().where(model_predictions.c.model_version == run_id)
            )
            conn.execute(
                shap_explanations.delete().where(shap_explanations.c.model_version == run_id)
            )
            if pred_rows:
                conn.execute(model_predictions.insert(), pred_rows)
            if shap_rows:
                conn.execute(shap_explanations.insert(), shap_rows)

    return Phase3ExperimentResult(
        run_id=run_id,
        dataset_source=config.dataset_source,
        run_dir=run_dir,
        metrics_summary=metrics_summary,
        explainability_summary=explainability_summary,
        leakage_passed=leakage_report.passed,
    )
