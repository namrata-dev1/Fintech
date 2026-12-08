-- FinSight AI — PostgreSQL Financial Analytics & Fraud KPI Reference Queries
-- Every query enforces single-dataset isolation (`dataset_source = :dataset_source`).
-- Temporal trends respect `time_semantics`:
--   * IEEE-CIS: relative 24h bins via `FLOOR((event_time_sec - min_t) / 86400)`
--   * IBM AML: wall-clock UTC day via `DATE_TRUNC('day', event_ts)`

-- 1. Overview KPIs by split
SELECT
    dataset_source,
    split_name,
    COUNT(*) AS tx_count,
    COALESCE(SUM(amount), 0) AS total_amount,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(AVG(CAST(is_fraud AS NUMERIC)), 6) AS fraud_rate,
    COALESCE(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END), 0) AS fraud_amount_exposure,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY amount) AS amount_p95
FROM transactions
WHERE dataset_source = :dataset_source
GROUP BY dataset_source, split_name
ORDER BY MIN(event_time_sec);

-- 2. Channel / Payment Format Breakdown
SELECT
    channel_or_type,
    COUNT(*) AS tx_count,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(AVG(CAST(is_fraud AS NUMERIC)), 6) AS fraud_rate,
    COALESCE(SUM(amount), 0) AS total_amount,
    COALESCE(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END), 0) AS fraud_amount_exposure
FROM transactions
WHERE dataset_source = :dataset_source
  AND split_name = :split_name
GROUP BY channel_or_type
ORDER BY fraud_amount_exposure DESC, tx_count DESC;

-- 3. Relative-Time Bucket Trend (safe for IEEE-CIS TransactionDT & IBM AML event_time_sec)
WITH bounds AS (
    SELECT MIN(event_time_sec) AS min_t
    FROM transactions
    WHERE dataset_source = :dataset_source
)
SELECT
    CAST((t.event_time_sec - b.min_t) / 86400 AS BIGINT) AS relative_day_bin,
    COUNT(*) AS tx_count,
    SUM(CASE WHEN t.is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(AVG(CAST(t.is_fraud AS NUMERIC)), 6) AS fraud_rate,
    COALESCE(SUM(t.amount), 0) AS total_amount
FROM transactions t
CROSS JOIN bounds b
WHERE t.dataset_source = :dataset_source
GROUP BY relative_day_bin
ORDER BY relative_day_bin;

-- 4. Causal Backward-Looking Entity Velocity (zero future rows)
SELECT
    tx_id,
    src_entity_id,
    event_time_sec,
    amount,
    COUNT(*) OVER (
        PARTITION BY src_entity_id
        ORDER BY event_time_sec, tx_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS prior_tx_count,
    COALESCE(
        SUM(amount) OVER (
            PARTITION BY src_entity_id
            ORDER BY event_time_sec, tx_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ),
        0
    ) AS prior_total_amount
FROM transactions
WHERE dataset_source = :dataset_source
  AND split_name = :split_name;

-- 5. E1 SQL Rule-Based Baseline Flagging (strictly causal, label-blind)
WITH causal_stats AS (
    SELECT
        tx_id,
        dataset_source,
        split_name,
        src_entity_id,
        event_time_sec,
        amount,
        is_fraud,
        COUNT(*) OVER (
            PARTITION BY src_entity_id
            ORDER BY event_time_sec, tx_id
            RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW
        ) - 1 AS trailing_24h_peer_count
    FROM transactions
    WHERE dataset_source = :dataset_source
      AND split_name = :split_name
)
SELECT
    tx_id,
    src_entity_id,
    amount,
    trailing_24h_peer_count,
    CASE
        WHEN amount >= :high_amount_threshold AND trailing_24h_peer_count >= :velocity_threshold THEN 1
        WHEN amount >= (:high_amount_threshold * 2.5) THEN 1
        ELSE 0
    END AS rule_e1_flag,
    is_fraud
FROM causal_stats;
