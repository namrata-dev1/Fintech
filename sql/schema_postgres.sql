-- FinSight AI — Canonical PostgreSQL Schema (Phase 2)
-- Preserves dataset-specific semantics:
--   * IEEE-CIS: TransactionDT is relative seconds (`time_semantics = 'relative_seconds'`, `event_ts IS NULL`).
--   * IBM AML: Timestamp is wall-clock UTC (`time_semantics = 'calendar_timestamp'`, `event_ts IS NOT NULL`).
--   * Strict dataset isolation via `dataset_source` on all analytical and graph tables.

CREATE TABLE IF NOT EXISTS datasets_registry (
    run_id VARCHAR(64) PRIMARY KEY,
    dataset_source VARCHAR(32) NOT NULL CHECK (dataset_source IN ('ieee_cis', 'ibm_aml')),
    config_hash VARCHAR(64) NOT NULL,
    total_rows BIGINT NOT NULL CHECK (total_rows >= 0),
    train_rows BIGINT NOT NULL CHECK (train_rows >= 0),
    val_rows BIGINT NOT NULL CHECK (val_rows >= 0),
    test_rows BIGINT NOT NULL CHECK (test_rows >= 0),
    train_max_time_sec BIGINT,
    val_min_time_sec BIGINT,
    val_max_time_sec BIGINT,
    test_min_time_sec BIGINT,
    leakage_verified BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id VARCHAR(192) PRIMARY KEY,
    dataset_source VARCHAR(32) NOT NULL CHECK (dataset_source IN ('ieee_cis', 'ibm_aml')),
    entity_key VARCHAR(128) NOT NULL,
    entity_type VARCHAR(32) NOT NULL CHECK (
        entity_type IN ('card', 'account', 'email_domain', 'device', 'address', 'merchant_or_channel')
    ),
    first_seen_time_sec BIGINT NOT NULL CHECK (first_seen_time_sec >= 0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (dataset_source, entity_type, entity_key)
);

CREATE TABLE IF NOT EXISTS transactions (
    tx_id VARCHAR(128) PRIMARY KEY,
    dataset_source VARCHAR(32) NOT NULL CHECK (dataset_source IN ('ieee_cis', 'ibm_aml')),
    raw_tx_id VARCHAR(128) NOT NULL,
    event_time_sec BIGINT NOT NULL CHECK (event_time_sec >= 0),
    event_ts TIMESTAMPTZ NULL,
    time_semantics VARCHAR(32) NOT NULL CHECK (time_semantics IN ('relative_seconds', 'calendar_timestamp')),
    amount NUMERIC(18, 4) NOT NULL CHECK (amount >= 0),
    currency VARCHAR(16) NOT NULL,
    channel_or_type VARCHAR(64) NOT NULL,
    src_entity_id VARCHAR(192) NOT NULL REFERENCES entities(entity_id),
    dst_entity_id VARCHAR(192) NULL REFERENCES entities(entity_id),
    device_sig VARCHAR(256) NULL,
    split_name VARCHAR(16) NOT NULL CHECK (split_name IN ('train', 'val', 'test')),
    feature_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_fraud SMALLINT NOT NULL CHECK (is_fraud IN (0, 1)),
    CONSTRAINT chk_time_semantics_consistency CHECK (
        (dataset_source = 'ieee_cis' AND time_semantics = 'relative_seconds' AND event_ts IS NULL)
        OR
        (dataset_source = 'ibm_aml' AND time_semantics = 'calendar_timestamp' AND event_ts IS NOT NULL)
    ),
    UNIQUE (dataset_source, raw_tx_id)
);

CREATE TABLE IF NOT EXISTS graph_edges (
    edge_id VARCHAR(192) PRIMARY KEY,
    dataset_source VARCHAR(32) NOT NULL CHECK (dataset_source IN ('ieee_cis', 'ibm_aml')),
    tx_id VARCHAR(128) NOT NULL REFERENCES transactions(tx_id) ON DELETE CASCADE,
    src_entity_id VARCHAR(192) NOT NULL REFERENCES entities(entity_id),
    dst_entity_id VARCHAR(192) NOT NULL REFERENCES entities(entity_id),
    edge_type VARCHAR(48) NOT NULL,
    weight_amount NUMERIC(18, 4) NOT NULL CHECK (weight_amount >= 0),
    event_time_sec BIGINT NOT NULL CHECK (event_time_sec >= 0),
    split_name VARCHAR(16) NOT NULL CHECK (split_name IN ('train', 'val', 'test'))
);

-- Downstream tables (populated in Phases 3-4; schema defined upfront for architectural continuity)
CREATE TABLE IF NOT EXISTS model_predictions (
    pred_id VARCHAR(128) PRIMARY KEY,
    dataset_source VARCHAR(32) NOT NULL CHECK (dataset_source IN ('ieee_cis', 'ibm_aml')),
    tx_id VARCHAR(128) NOT NULL REFERENCES transactions(tx_id) ON DELETE CASCADE,
    model_version VARCHAR(64) NOT NULL,
    fraud_prob DOUBLE PRECISION NOT NULL CHECK (fraud_prob >= 0.0 AND fraud_prob <= 1.0),
    anomaly_score DOUBLE PRECISION NULL,
    hybrid_score DOUBLE PRECISION NULL,
    risk_tier VARCHAR(16) NOT NULL CHECK (risk_tier IN ('low', 'medium', 'high')),
    scored_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS shap_explanations (
    tx_id VARCHAR(128) NOT NULL REFERENCES transactions(tx_id) ON DELETE CASCADE,
    model_version VARCHAR(64) NOT NULL,
    base_value DOUBLE PRECISION NOT NULL,
    top_features JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tx_id, model_version)
);

CREATE TABLE IF NOT EXISTS knowledge_docs (
    doc_id VARCHAR(64) PRIMARY KEY,
    title VARCHAR(256) NOT NULL,
    category VARCHAR(64) NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS investigation_cases (
    case_id VARCHAR(128) PRIMARY KEY,
    dataset_source VARCHAR(32) NOT NULL CHECK (dataset_source IN ('ieee_cis', 'ibm_aml')),
    tx_id VARCHAR(128) NOT NULL REFERENCES transactions(tx_id) ON DELETE CASCADE,
    subgraph_summary JSONB NOT NULL,
    rag_citations JSONB NOT NULL,
    generated_brief TEXT NOT NULL,
    evidence_hash VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Performance indexes for chronological slicing, velocity queries, and graph lookbacks
CREATE INDEX IF NOT EXISTS idx_tx_source_time ON transactions (dataset_source, event_time_sec, tx_id);
CREATE INDEX IF NOT EXISTS idx_tx_source_split ON transactions (dataset_source, split_name);
CREATE INDEX IF NOT EXISTS idx_tx_src_entity_time ON transactions (dataset_source, src_entity_id, event_time_sec);
CREATE INDEX IF NOT EXISTS idx_tx_dst_entity_time ON transactions (dataset_source, dst_entity_id, event_time_sec);
CREATE INDEX IF NOT EXISTS idx_edges_source_time ON graph_edges (dataset_source, event_time_sec);
CREATE INDEX IF NOT EXISTS idx_edges_src_dst ON graph_edges (dataset_source, src_entity_id, dst_entity_id, event_time_sec);
CREATE INDEX IF NOT EXISTS idx_entities_source_type ON entities (dataset_source, entity_type);
