"""Explainability preparation: feature importance extraction and TreeSHAP integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap


def extract_model_feature_importance(
    model: Any,
    feature_names: list[str],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Extract normalized global feature importance across tree and linear models."""
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=np.float64)
    elif hasattr(model, "coef_"):
        raw = np.abs(np.asarray(model.coef_, dtype=np.float64)).ravel()
    else:
        raise ValueError("Model does not expose feature_importances_ or coef_.")

    total = float(raw.sum())
    norm = raw / total if total > 0 else raw
    order = np.argsort(-norm, kind="mergesort")[:top_k]

    return [
        {
            "feature": feature_names[int(i)],
            "importance": round(float(norm[int(i)]), 6),
            "feature_group": "graph" if feature_names[int(i)].startswith("gx_") else "tabular",
        }
        for i in order
    ]


@dataclass
class ShapAuditSummary:
    """Summary of TreeSHAP global attributions and additivity checks."""

    n_samples: int
    base_value: float
    max_additivity_error: float
    additivity_passed: bool
    graph_attribution_share: float
    tabular_attribution_share: float
    top_global_features: list[dict[str, Any]]


class TreeShapAnalyzer:
    """TreeSHAP wrapper preparing structured local & global attributions for Phase 4 RAG."""

    def __init__(self, xgb_model: Any, feature_names: list[str]) -> None:
        self.model = xgb_model
        self.feature_names = list(feature_names)
        self.explainer = shap.TreeExplainer(xgb_model)

    def _compute_values(self, X: pd.DataFrame) -> tuple[float, np.ndarray]:
        shap_vals = np.asarray(self.explainer.shap_values(X), dtype=np.float64)
        if shap_vals.ndim == 3:
            # Binary classifiers returning shape (n, p, 2) -> positive class slice
            shap_vals = shap_vals[:, :, 1]
        base_raw = self.explainer.expected_value
        if isinstance(base_raw, (list, np.ndarray)):
            base_val = float(np.asarray(base_raw).ravel()[-1])
        else:
            base_val = float(base_raw)
        return base_val, shap_vals

    def audit_global(
        self,
        X_sample: pd.DataFrame,
        top_k: int = 15,
        additivity_tol: float = 1e-3,
    ) -> ShapAuditSummary:
        """Compute global SHAP importances, graph-vs-tabular share, and verify additivity."""
        if X_sample.empty:
            raise ValueError("X_sample cannot be empty for SHAP audit.")

        base_val, shap_vals = self._compute_values(X_sample)
        margins = self.model.predict(X_sample, output_margin=True)
        reconstructed = base_val + shap_vals.sum(axis=1)
        max_err = float(np.max(np.abs(reconstructed - np.asarray(margins, dtype=np.float64))))

        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        total_abs = float(mean_abs.sum())
        graph_mask = np.array([f.startswith("gx_") for f in self.feature_names], dtype=bool)
        graph_share = float(mean_abs[graph_mask].sum() / total_abs) if total_abs > 0 else 0.0
        tab_share = 1.0 - graph_share if total_abs > 0 else 0.0

        order = np.argsort(-mean_abs, kind="mergesort")[:top_k]
        top_feats = [
            {
                "feature": self.feature_names[int(i)],
                "mean_abs_shap": round(float(mean_abs[int(i)]), 6),
                "feature_group": "graph" if self.feature_names[int(i)].startswith("gx_") else "tabular",
            }
            for i in order
        ]

        return ShapAuditSummary(
            n_samples=int(len(X_sample)),
            base_value=round(base_val, 6),
            max_additivity_error=round(max_err, 6),
            additivity_passed=max_err <= additivity_tol,
            graph_attribution_share=round(graph_share, 6),
            tabular_attribution_share=round(tab_share, 6),
            top_global_features=top_feats,
        )

    def explain_row(self, row_df: pd.DataFrame, top_k: int = 10) -> dict[str, Any]:
        """Produce compact JSON-serializable local SHAP attribution payload for one transaction."""
        if len(row_df) != 1:
            raise ValueError("explain_row expects a single-row DataFrame.")
        base_val, shap_vals = self._compute_values(row_df)
        vec = shap_vals[0]
        vals = row_df.iloc[0].to_numpy(dtype=np.float64)
        order = np.argsort(-np.abs(vec), kind="mergesort")[:top_k]

        top_features = [
            {
                "feature": self.feature_names[int(i)],
                "value": round(float(vals[int(i)]), 6),
                "shap_value": round(float(vec[int(i)]), 6),
                "feature_group": "graph" if self.feature_names[int(i)].startswith("gx_") else "tabular",
            }
            for i in order
        ]
        return {
            "base_value": round(base_val, 6),
            "raw_margin": round(float(base_val + vec.sum()), 6),
            "top_features": top_features,
        }
