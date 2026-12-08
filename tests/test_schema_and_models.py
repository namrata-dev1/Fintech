"""Tests for canonical Pydantic data models and SQL/PostgreSQL schema constraints."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, inspect
from sqlalchemy.exc import IntegrityError

from finsight.db.tables import entities, transactions
from finsight.models.canonical import CanonicalTransaction


def test_ieee_cis_rejects_calendar_timestamp() -> None:
    with pytest.raises(ValidationError, match="relative time"):
        CanonicalTransaction(
            tx_id="ieee_cis:1",
            dataset_source="ieee_cis",
            raw_tx_id="1",
            event_time_sec=86400,
            event_ts=datetime(2020, 1, 1, tzinfo=timezone.utc),
            time_semantics="relative_seconds",
            amount=Decimal("50.00"),
            currency="USD",
            channel_or_type="W",
            src_entity_id="ieee_cis:card:1001",
            split_name="train",
            is_fraud=0,
        )


def test_ibm_aml_requires_calendar_timestamp() -> None:
    with pytest.raises(ValidationError, match="calendar event_ts"):
        CanonicalTransaction(
            tx_id="ibm_aml:1",
            dataset_source="ibm_aml",
            raw_tx_id="1",
            event_time_sec=1661990400,
            event_ts=None,
            time_semantics="calendar_timestamp",
            amount=Decimal("100.00"),
            currency="US Dollar",
            channel_or_type="Wire",
            src_entity_id="ibm_aml:account:001:800001",
            dst_entity_id="ibm_aml:account:002:800002",
            split_name="train",
            is_fraud=0,
        )


def test_canonical_transaction_rejects_target_in_payload() -> None:
    with pytest.raises(ValidationError, match="Target leakage"):
        CanonicalTransaction(
            tx_id="ieee_cis:2",
            dataset_source="ieee_cis",
            raw_tx_id="2",
            event_time_sec=86450,
            event_ts=None,
            time_semantics="relative_seconds",
            amount=Decimal("25.00"),
            currency="USD",
            channel_or_type="W",
            src_entity_id="ieee_cis:card:1001",
            split_name="train",
            feature_payload={"isFraud": 1},
            is_fraud=1,
        )


def test_db_schema_tables_and_semantics_constraint(sqlite_engine: Engine) -> None:
    inspector = inspect(sqlite_engine)
    table_names = set(inspector.get_table_names())
    expected = {
        "datasets_registry",
        "entities",
        "transactions",
        "graph_edges",
        "model_predictions",
        "shap_explanations",
        "knowledge_docs",
        "investigation_cases",
    }
    assert expected.issubset(table_names)

    with sqlite_engine.begin() as conn:
        conn.execute(
            entities.insert(),
            {
                "entity_id": "ieee_cis:card:1001",
                "dataset_source": "ieee_cis",
                "entity_key": "1001",
                "entity_type": "card",
                "first_seen_time_sec": 86400,
                "metadata": {},
            },
        )

    # Attempting to store an IEEE-CIS row with non-null event_ts violates DB CHECK constraint
    with pytest.raises(IntegrityError):
        with sqlite_engine.begin() as conn:
            conn.execute(
                transactions.insert(),
                {
                    "tx_id": "ieee_cis:bad",
                    "dataset_source": "ieee_cis",
                    "raw_tx_id": "bad",
                    "event_time_sec": 86400,
                    "event_ts": datetime(2020, 1, 1, tzinfo=timezone.utc),
                    "time_semantics": "relative_seconds",
                    "amount": 10.0,
                    "currency": "USD",
                    "channel_or_type": "W",
                    "src_entity_id": "ieee_cis:card:1001",
                    "dst_entity_id": None,
                    "device_sig": None,
                    "split_name": "train",
                    "feature_payload": {},
                    "is_fraud": 0,
                },
            )


def test_postgres_ddl_contains_all_canonical_tables() -> None:
    ddl_path = Path("sql/schema_postgres.sql")
    assert ddl_path.exists()
    ddl = ddl_path.read_text(encoding="utf-8")
    for tbl in (
        "datasets_registry",
        "entities",
        "transactions",
        "graph_edges",
        "model_predictions",
        "shap_explanations",
        "knowledge_docs",
        "investigation_cases",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in ddl
    assert "chk_time_semantics_consistency" in ddl
