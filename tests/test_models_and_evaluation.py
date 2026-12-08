"""Tests for supervised ML models, unsupervised anomaly baselines, calibration, and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finsight.models.anomaly import HybridScoreFusion, UnsupervisedAnomalyDetector
from finsight.models.evaluation import (
    bootstrap_metric_ci,
    evaluate_predictions,
    precision_at_k,
    recall_at_fixed_fpr,
)
from finsight.models.supervised import (
    ValidationCalibrator,
    compute_scale_pos_weight,
    fit_supervised_model,
    select_validation_threshold,
)


def _synthetic_imbalanced_splits(seed: int = 42):
    rng = np.random.default_rng(seed)
    n_tr, n_va, n_te = 200, 80, 80

    def _make(n: int):
        X = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, size=n),
                "f2": rng.normal(0, 1, size=n),
                "f3": rng.uniform(0, 10, size=n),
            }
        )
        logits = -2.6 + 1.8 * X["f1"].to_numpy() + 0.9 * (X["f3"].to_numpy() > 7.5)
        probs = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.random(n) < probs).astype(np.int32)
        # Ensure at least a couple positives for deterministic testing
        if y.sum() < 3:
            y[:3] = 1
        amt = np.round(rng.lognormal(4.0, 0.8, size=n), 2)
        return X, y, amt

    return _make(n_tr), _make(n_va), _make(n_te)


def test_supervised_models_and_validation_calibration() -> None:
    (X_tr, y_tr, _), (X_va, y_va, amt_va), (X_te, y_te, amt_te) = _synthetic_imbalanced_splits()
    assert compute_scale_pos_weight(y_tr) > 1.0

    for name in ("logreg", "random_forest", "xgboost"):
        clf = fit_supervised_model(name, X_tr, y_tr, random_state=42)
        raw_va = clf.predict_proba(X_va)[:, 1]
        raw_te = clf.predict_proba(X_te)[:, 1]

        cal = ValidationCalibrator(method="isotonic").fit(raw_va, y_va)
        cal_va = cal.transform(raw_va)
        cal_te = cal.transform(raw_te)
        assert np.all((cal_te >= 0.0) & (cal_te <= 1.0))

        th = select_validation_threshold(y_va, cal_va, beta=2.0)
        metrics = evaluate_predictions(y_te, cal_te, threshold=th, amounts=amt_te, is_probability=True)
        assert 0.0 <= metrics["pr_auc"] <= 1.0
        assert 0.0 <= metrics["brier_score"] <= 1.0
        assert "cost_analysis" in metrics


def test_unsupervised_anomaly_detectors_and_hybrid_fusion() -> None:
    (X_tr, y_tr, _), (X_va, y_va, _), (X_te, y_te, _) = _synthetic_imbalanced_splits()

    scores = {}
    for method in ("isolation_forest", "lof", "pca_recon"):
        det = UnsupervisedAnomalyDetector(method=method, random_state=42).fit(X_tr)
        s_va = det.score(X_va)
        s_te = det.score(X_te)
        assert len(s_te) == len(X_te)
        assert np.all((s_te >= 0.0) & (s_te <= 1.0))
        scores[method] = (s_va, s_te)

    clf = fit_supervised_model("xgboost", X_tr, y_tr, random_state=42)
    sup_va = clf.predict_proba(X_va)[:, 1]
    sup_te = clf.predict_proba(X_te)[:, 1]

    fusion = HybridScoreFusion(random_state=42).fit(sup_va, scores["isolation_forest"][0], y_va)
    fused_te = fusion.predict_proba(sup_te, scores["isolation_forest"][1])
    assert len(fused_te) == len(X_te)
    assert np.all((fused_te >= 0.0) & (fused_te <= 1.0))


def test_ranking_metrics_and_bootstrap_ci() -> None:
    y_true = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    y_score = np.array([0.95, 0.90, 0.85, 0.70, 0.40, 0.30, 0.20, 0.10, 0.05, 0.01])

    p3, eff_k = precision_at_k(y_true, y_score, k=3)
    assert eff_k == 3
    assert abs(p3 - (2.0 / 3.0)) < 1e-6

    rec_15 = recall_at_fixed_fpr(y_true, y_score, max_fpr=0.15)
    assert rec_15 >= (2.0 / 3.0)

    ci = bootstrap_metric_ci(
        y_true, y_score, lambda yt, ys: precision_at_k(yt, ys, k=3)[0], n_boot=50, seed=42
    )
    assert ci["ci_lower"] <= ci["point_estimate"] <= ci["ci_upper"]
