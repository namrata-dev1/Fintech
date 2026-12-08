"""SQLAlchemy Core table definitions aligned with sql/schema_postgres.sql."""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()

JSONType = JSON().with_variant(JSONB(), "postgresql")

datasets_registry = Table(
    "datasets_registry",
    metadata,
    Column("run_id", String(64), primary_key=True),
    Column("dataset_source", String(32), nullable=False),
    Column("config_hash", String(64), nullable=False),
    Column("total_rows", BigInteger, nullable=False),
    Column("train_rows", BigInteger, nullable=False),
    Column("val_rows", BigInteger, nullable=False),
    Column("test_rows", BigInteger, nullable=False),
    Column("train_max_time_sec", BigInteger, nullable=True),
    Column("val_min_time_sec", BigInteger, nullable=True),
    Column("val_max_time_sec", BigInteger, nullable=True),
    Column("test_min_time_sec", BigInteger, nullable=True),
    Column("leakage_verified", Boolean, nullable=False, server_default="0"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("dataset_source IN ('ieee_cis', 'ibm_aml')", name="chk_reg_source"),
)

entities = Table(
    "entities",
    metadata,
    Column("entity_id", String(192), primary_key=True),
    Column("dataset_source", String(32), nullable=False),
    Column("entity_key", String(128), nullable=False),
    Column("entity_type", String(32), nullable=False),
    Column("first_seen_time_sec", BigInteger, nullable=False),
    Column("metadata", JSONType, nullable=False),
    CheckConstraint("dataset_source IN ('ieee_cis', 'ibm_aml')", name="chk_ent_source"),
    CheckConstraint(
        "entity_type IN ('card', 'account', 'email_domain', 'device', 'address', 'merchant_or_channel')",
        name="chk_ent_type",
    ),
    CheckConstraint("first_seen_time_sec >= 0", name="chk_ent_first_seen"),
    UniqueConstraint("dataset_source", "entity_type", "entity_key", name="uq_ent_source_type_key"),
)

transactions = Table(
    "transactions",
    metadata,
    Column("tx_id", String(128), primary_key=True),
    Column("dataset_source", String(32), nullable=False),
    Column("raw_tx_id", String(128), nullable=False),
    Column("event_time_sec", BigInteger, nullable=False),
    Column("event_ts", DateTime(timezone=True), nullable=True),
    Column("time_semantics", String(32), nullable=False),
    Column("amount", Numeric(18, 4), nullable=False),
    Column("currency", String(16), nullable=False),
    Column("channel_or_type", String(64), nullable=False),
    Column("src_entity_id", String(192), ForeignKey("entities.entity_id"), nullable=False),
    Column("dst_entity_id", String(192), ForeignKey("entities.entity_id"), nullable=True),
    Column("device_sig", String(256), nullable=True),
    Column("split_name", String(16), nullable=False),
    Column("feature_payload", JSONType, nullable=False),
    Column("is_fraud", SmallInteger, nullable=False),
    CheckConstraint("dataset_source IN ('ieee_cis', 'ibm_aml')", name="chk_tx_source"),
    CheckConstraint("event_time_sec >= 0", name="chk_tx_time"),
    CheckConstraint(
        "time_semantics IN ('relative_seconds', 'calendar_timestamp')",
        name="chk_tx_semantics",
    ),
    CheckConstraint("amount >= 0", name="chk_tx_amount"),
    CheckConstraint("split_name IN ('train', 'val', 'test')", name="chk_tx_split"),
    CheckConstraint("is_fraud IN (0, 1)", name="chk_tx_fraud"),
    CheckConstraint(
        "(dataset_source = 'ieee_cis' AND time_semantics = 'relative_seconds' AND event_ts IS NULL) "
        "OR (dataset_source = 'ibm_aml' AND time_semantics = 'calendar_timestamp' AND event_ts IS NOT NULL)",
        name="chk_time_semantics_consistency",
    ),
    UniqueConstraint("dataset_source", "raw_tx_id", name="uq_tx_source_raw"),
)

graph_edges = Table(
    "graph_edges",
    metadata,
    Column("edge_id", String(192), primary_key=True),
    Column("dataset_source", String(32), nullable=False),
    Column("tx_id", String(128), ForeignKey("transactions.tx_id", ondelete="CASCADE"), nullable=False),
    Column("src_entity_id", String(192), ForeignKey("entities.entity_id"), nullable=False),
    Column("dst_entity_id", String(192), ForeignKey("entities.entity_id"), nullable=False),
    Column("edge_type", String(48), nullable=False),
    Column("weight_amount", Numeric(18, 4), nullable=False),
    Column("event_time_sec", BigInteger, nullable=False),
    Column("split_name", String(16), nullable=False),
    CheckConstraint("dataset_source IN ('ieee_cis', 'ibm_aml')", name="chk_edge_source"),
    CheckConstraint("weight_amount >= 0", name="chk_edge_weight"),
    CheckConstraint("event_time_sec >= 0", name="chk_edge_time"),
    CheckConstraint("split_name IN ('train', 'val', 'test')", name="chk_edge_split"),
)

model_predictions = Table(
    "model_predictions",
    metadata,
    Column("pred_id", String(128), primary_key=True),
    Column("dataset_source", String(32), nullable=False),
    Column("tx_id", String(128), ForeignKey("transactions.tx_id", ondelete="CASCADE"), nullable=False),
    Column("model_version", String(64), nullable=False),
    Column("fraud_prob", Float, nullable=False),
    Column("anomaly_score", Float, nullable=True),
    Column("hybrid_score", Float, nullable=True),
    Column("risk_tier", String(16), nullable=False),
    Column("scored_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

shap_explanations = Table(
    "shap_explanations",
    metadata,
    Column("tx_id", String(128), ForeignKey("transactions.tx_id", ondelete="CASCADE"), primary_key=True),
    Column("model_version", String(64), primary_key=True),
    Column("base_value", Float, nullable=False),
    Column("top_features", JSONType, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

knowledge_docs = Table(
    "knowledge_docs",
    metadata,
    Column("doc_id", String(64), primary_key=True),
    Column("title", String(256), nullable=False),
    Column("category", String(64), nullable=False),
    Column("content", Text, nullable=False),
    Column("metadata", JSONType, nullable=False),
)

investigation_cases = Table(
    "investigation_cases",
    metadata,
    Column("case_id", String(128), primary_key=True),
    Column("dataset_source", String(32), nullable=False),
    Column("tx_id", String(128), ForeignKey("transactions.tx_id", ondelete="CASCADE"), nullable=False),
    Column("subgraph_summary", JSONType, nullable=False),
    Column("rag_citations", JSONType, nullable=False),
    Column("generated_brief", Text, nullable=False),
    Column("evidence_hash", String(64), nullable=False),
    Column("status", String(32), nullable=False, server_default="open"),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

Index("idx_tx_source_time", transactions.c.dataset_source, transactions.c.event_time_sec, transactions.c.tx_id)
Index("idx_tx_source_split", transactions.c.dataset_source, transactions.c.split_name)
Index("idx_tx_src_entity_time", transactions.c.dataset_source, transactions.c.src_entity_id, transactions.c.event_time_sec)
Index("idx_tx_dst_entity_time", transactions.c.dataset_source, transactions.c.dst_entity_id, transactions.c.event_time_sec)
Index("idx_edges_source_time", graph_edges.c.dataset_source, graph_edges.c.event_time_sec)
Index(
    "idx_edges_src_dst",
    graph_edges.c.dataset_source,
    graph_edges.c.src_entity_id,
    graph_edges.c.dst_entity_id,
    graph_edges.c.event_time_sec,
)
Index("idx_entities_source_type", entities.c.dataset_source, entities.c.entity_type)
