"""Parameterized SQL analytics and fraud KPI runner (PostgreSQL & SQLite compatible)."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from finsight.models.canonical import DatasetSource, SplitName


def compute_overview_kpis(engine: Engine, dataset_source: DatasetSource) -> pd.DataFrame:
    """Compute volume, amount exposure, and fraud rate per split for one isolated dataset."""
    query = text(
        """
        SELECT
            dataset_source,
            split_name,
            COUNT(*) AS tx_count,
            COALESCE(SUM(CAST(amount AS REAL)), 0.0) AS total_amount,
            SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
            AVG(CAST(is_fraud AS REAL)) AS fraud_rate,
            COALESCE(SUM(CASE WHEN is_fraud = 1 THEN CAST(amount AS REAL) ELSE 0.0 END), 0.0) AS fraud_amount_exposure,
            MIN(event_time_sec) AS min_time_sec,
            MAX(event_time_sec) AS max_time_sec
        FROM transactions
        WHERE dataset_source = :dataset_source
        GROUP BY dataset_source, split_name
        ORDER BY MIN(event_time_sec) ASC
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql_query(query, conn, params={"dataset_source": dataset_source})
    if not df.empty:
        df["fraud_amount_share"] = df["fraud_amount_exposure"] / df["total_amount"].replace(0.0, float("nan"))
        df["fraud_amount_share"] = df["fraud_amount_share"].fillna(0.0)
    return df


def compute_channel_kpis(
    engine: Engine,
    dataset_source: DatasetSource,
    split_name: SplitName | None = None,
) -> pd.DataFrame:
    """Compute fraud rate and financial exposure grouped by channel_or_type."""
    sql = """
        SELECT
            channel_or_type,
            COUNT(*) AS tx_count,
            SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
            AVG(CAST(is_fraud AS REAL)) AS fraud_rate,
            COALESCE(SUM(CAST(amount AS REAL)), 0.0) AS total_amount,
            COALESCE(SUM(CASE WHEN is_fraud = 1 THEN CAST(amount AS REAL) ELSE 0.0 END), 0.0) AS fraud_amount_exposure
        FROM transactions
        WHERE dataset_source = :dataset_source
    """
    params: dict[str, Any] = {"dataset_source": dataset_source}
    if split_name is not None:
        sql += " AND split_name = :split_name"
        params["split_name"] = split_name
    sql += " GROUP BY channel_or_type ORDER BY fraud_amount_exposure DESC, tx_count DESC"

    with engine.connect() as conn:
        return pd.read_sql_query(text(sql), conn, params=params)


def compute_relative_time_trends(
    engine: Engine,
    dataset_source: DatasetSource,
    bucket_seconds: int = 86400,
) -> pd.DataFrame:
    """Aggregate transaction volume and fraud rate over relative time buckets.

    Uses offset from dataset min(event_time_sec), preserving IEEE-CIS relative TransactionDT semantics.
    """
    if bucket_seconds <= 0:
        raise ValueError("bucket_seconds must be positive.")

    query = text(
        """
        WITH bounds AS (
            SELECT MIN(event_time_sec) AS min_t
            FROM transactions
            WHERE dataset_source = :dataset_source
        )
        SELECT
            CAST((t.event_time_sec - b.min_t) / :bucket_seconds AS INTEGER) AS time_bucket,
            COUNT(*) AS tx_count,
            SUM(CASE WHEN t.is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
            AVG(CAST(t.is_fraud AS REAL)) AS fraud_rate,
            COALESCE(SUM(CAST(t.amount AS REAL)), 0.0) AS total_amount
        FROM transactions t
        CROSS JOIN bounds b
        WHERE t.dataset_source = :dataset_source
        GROUP BY CAST((t.event_time_sec - b.min_t) / :bucket_seconds AS INTEGER)
        ORDER BY time_bucket ASC
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(
            query, conn, params={"dataset_source": dataset_source, "bucket_seconds": bucket_seconds}
        )


def compute_src_entity_velocity(
    engine: Engine,
    dataset_source: DatasetSource,
    split_name: SplitName | None = None,
) -> pd.DataFrame:
    """Compute strictly causal backward-looking entity transaction velocity via SQL window functions."""
    sql = """
        SELECT
            tx_id,
            src_entity_id,
            event_time_sec,
            CAST(amount AS REAL) AS amount,
            COUNT(*) OVER (
                PARTITION BY src_entity_id
                ORDER BY event_time_sec ASC, tx_id ASC
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS prior_tx_count,
            COALESCE(
                SUM(CAST(amount AS REAL)) OVER (
                    PARTITION BY src_entity_id
                    ORDER BY event_time_sec ASC, tx_id ASC
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ),
                0.0
            ) AS prior_total_amount
        FROM transactions
        WHERE dataset_source = :dataset_source
    """
    params: dict[str, Any] = {"dataset_source": dataset_source}
    if split_name is not None:
        sql += " AND split_name = :split_name"
        params["split_name"] = split_name
    sql += " ORDER BY event_time_sec ASC, tx_id ASC"

    with engine.connect() as conn:
        return pd.read_sql_query(text(sql), conn, params=params)


def compute_e1_rule_baseline(
    engine: Engine,
    dataset_source: DatasetSource,
    split_name: SplitName,
    high_amount_threshold: float = 250.0,
    velocity_threshold: int = 3,
    window_sec: int = 86400,
) -> dict[str, Any]:
    """Evaluate SQL rule-based baseline (E1) using strictly causal trailing entity counts."""
    query = text(
        """
        WITH ranked AS (
            SELECT
                t1.tx_id,
                t1.src_entity_id,
                CAST(t1.amount AS REAL) AS amount,
                t1.is_fraud,
                (
                    SELECT COUNT(*)
                    FROM transactions t2
                    WHERE t2.dataset_source = t1.dataset_source
                      AND t2.src_entity_id = t1.src_entity_id
                      AND t2.event_time_sec >= (t1.event_time_sec - :window_sec)
                      AND (
                          t2.event_time_sec < t1.event_time_sec
                          OR (t2.event_time_sec = t1.event_time_sec AND t2.tx_id < t1.tx_id)
                      )
                ) AS trailing_prior_count
            FROM transactions t1
            WHERE t1.dataset_source = :dataset_source
              AND t1.split_name = :split_name
        )
        SELECT
            tx_id,
            src_entity_id,
            amount,
            trailing_prior_count,
            CASE
                WHEN amount >= :high_amount AND trailing_prior_count >= :velocity_thresh THEN 1
                WHEN amount >= (:high_amount * 2.5) THEN 1
                ELSE 0
            END AS rule_e1_flag,
            is_fraud
        FROM ranked
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql_query(
            query,
            conn,
            params={
                "dataset_source": dataset_source,
                "split_name": split_name,
                "window_sec": window_sec,
                "high_amount": high_amount_threshold,
                "velocity_thresh": velocity_threshold,
            },
        )

    tp = int(((df["rule_e1_flag"] == 1) & (df["is_fraud"] == 1)).sum())
    fp = int(((df["rule_e1_flag"] == 1) & (df["is_fraud"] == 0)).sum())
    fn = int(((df["rule_e1_flag"] == 0) & (df["is_fraud"] == 1)).sum())
    tn = int(((df["rule_e1_flag"] == 0) & (df["is_fraud"] == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "dataset_source": dataset_source,
        "split_name": split_name,
        "total_rows": int(len(df)),
        "flagged_count": int(df["rule_e1_flag"].sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "fpr": round(fpr, 6),
    }


def generate_analytics_report(engine: Engine, dataset_source: DatasetSource) -> dict[str, Any]:
    """Build a complete Phase 2 SQL KPI report for a single dataset_source."""
    overview = compute_overview_kpis(engine, dataset_source)
    channels = compute_channel_kpis(engine, dataset_source)
    trends = compute_relative_time_trends(engine, dataset_source)
    e1_val = compute_e1_rule_baseline(engine, dataset_source, split_name="val")
    return {
        "dataset_source": dataset_source,
        "overview_by_split": overview.to_dict(orient="records"),
        "channel_breakdown": channels.to_dict(orient="records"),
        "time_buckets_count": int(len(trends)),
        "e1_rule_baseline_val": e1_val,
    }
