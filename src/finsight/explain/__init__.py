"""Explainability preparation: feature importance and TreeSHAP integration."""

from finsight.explain.shap_prep import (
    ShapAuditSummary,
    TreeShapAnalyzer,
    extract_model_feature_importance,
)

__all__ = [
    "ShapAuditSummary",
    "TreeShapAnalyzer",
    "extract_model_feature_importance",
]
