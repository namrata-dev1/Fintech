"""Database schema definitions and session/loading utilities."""

from finsight.db.session import create_db_engine, init_schema, load_canonical_to_db
from finsight.db.tables import (
    datasets_registry,
    entities,
    graph_edges,
    investigation_cases,
    knowledge_docs,
    metadata,
    model_predictions,
    shap_explanations,
    transactions,
)

__all__ = [
    "create_db_engine",
    "datasets_registry",
    "entities",
    "graph_edges",
    "init_schema",
    "investigation_cases",
    "knowledge_docs",
    "load_canonical_to_db",
    "metadata",
    "model_predictions",
    "shap_explanations",
    "transactions",
]
