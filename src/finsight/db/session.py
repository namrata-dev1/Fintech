"""Database engine, schema initialization, and chunked canonical loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, create_engine, event, text

from finsight.db.tables import (
    datasets_registry,
    entities,
    graph_edges,
    metadata,
    transactions,
)


def create_db_engine(db_url: str) -> Engine:
    """Create a SQLAlchemy engine configured for PostgreSQL or local SQLite test runs."""
    eng = create_engine(db_url, pool_pre_ping=True, future=True)
    if eng.dialect.name == "sqlite":
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_conn: Any, _conn_record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()
    return eng


def init_schema(engine: Engine, schema_sql_path: Path | None = None) -> None:
    """Initialize schema using native PostgreSQL DDL on Postgres, or SQLAlchemy metadata on SQLite."""
    if engine.dialect.name == "postgresql" and schema_sql_path is not None and schema_sql_path.exists():
        ddl = schema_sql_path.read_text(encoding="utf-8")
        with engine.begin() as conn:
            for stmt in [s.strip() for s in ddl.split(";") if s.strip()]:
                conn.execute(text(stmt))
    else:
        metadata.create_all(engine)


def _chunked_insert(
    engine: Engine,
    table: Any,
    records: list[dict[str, Any]],
    chunk_size: int = 2000,
) -> int:
    """Insert records in memory-bounded batches."""
    if not records:
        return 0
    inserted = 0
    with engine.begin() as conn:
        for start in range(0, len(records), chunk_size):
            batch = records[start : start + chunk_size]
            conn.execute(table.insert(), batch)
            inserted += len(batch)
    return inserted


def _clean_record_value(val: Any) -> Any:
    if pd.isna(val):
        return None
    if hasattr(val, "to_pydatetime"):
        return val.to_pydatetime()
    return val


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        records.append({k: _clean_record_value(v) for k, v in row.items()})
    return records


def load_canonical_to_db(
    engine: Engine,
    entities_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    registry_record: dict[str, Any] | None = None,
    chunk_size: int = 2000,
    replace_dataset_source: str | None = None,
) -> dict[str, int]:
    """Load canonical entity, transaction, and graph_edge DataFrames into SQL database."""
    if replace_dataset_source:
        with engine.begin() as conn:
            conn.execute(
                graph_edges.delete().where(graph_edges.c.dataset_source == replace_dataset_source)
            )
            conn.execute(
                transactions.delete().where(transactions.c.dataset_source == replace_dataset_source)
            )
            conn.execute(
                entities.delete().where(entities.c.dataset_source == replace_dataset_source)
            )

    ent_count = _chunked_insert(engine, entities, _df_to_records(entities_df), chunk_size=chunk_size)
    tx_count = _chunked_insert(
        engine, transactions, _df_to_records(transactions_df), chunk_size=chunk_size
    )
    edge_count = _chunked_insert(engine, graph_edges, _df_to_records(edges_df), chunk_size=chunk_size)

    if registry_record is not None:
        with engine.begin() as conn:
            conn.execute(datasets_registry.insert(), [registry_record])

    return {
        "entities_inserted": ent_count,
        "transactions_inserted": tx_count,
        "edges_inserted": edge_count,
    }
