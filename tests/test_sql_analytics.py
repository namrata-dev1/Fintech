"""Tests for SQL-based financial analytics, causal velocity, and E1 fraud KPIs."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine

from finsight.analytics.sql_kpis import (
    compute_channel_kpis,
    compute_e1_rule_baseline,
    compute_overview_kpis,
    compute_relative_time_trends,
    compute_src_entity_velocity,
    generate_analytics_report,
)
from finsight.data.ingestion import ingest_ibm_aml, ingest_ieee_cis
from finsight.db.session import load_canonical_to_db
from finsight.etl.splitter import assign_chronological_splits


def test_sql_analytics_isolation_and_causal_velocity(
    sqlite_engine: Engine,
    ieee_sample_paths: tuple[Path, Path],
    ibm_sample_path: Path,
) -> None:
    ieee_tx, ieee_id = ieee_sample_paths
    ieee_bundle = ingest_ieee_cis(ieee_tx, ieee_id, max_rows=180)
    ieee_tx_s, ieee_edges_s, _, _ = assign_chronological_splits(
        ieee_bundle.transactions, ieee_bundle.graph_edges, ieee_bundle.features
    )

    ibm_bundle = ingest_ibm_aml(ibm_sample_path, max_rows=120)
    ibm_tx_s, ibm_edges_s, _, _ = assign_chronological_splits(
        ibm_bundle.transactions, ibm_bundle.graph_edges, ibm_bundle.features
    )

    # Load both datasets into shared DB; queries MUST stay strictly isolated by dataset_source
    load_canonical_to_db(sqlite_engine, ieee_bundle.entities, ieee_tx_s, ieee_edges_s)
    load_canonical_to_db(sqlite_engine, ibm_bundle.entities, ibm_tx_s, ibm_edges_s)

    ieee_overview = compute_overview_kpis(sqlite_engine, "ieee_cis")
    ibm_overview = compute_overview_kpis(sqlite_engine, "ibm_aml")
    assert int(ieee_overview["tx_count"].sum()) == 180
    assert int(ibm_overview["tx_count"].sum()) == 120
    assert set(ieee_overview["dataset_source"]) == {"ieee_cis"}
    assert set(ibm_overview["dataset_source"]) == {"ibm_aml"}

    channels = compute_channel_kpis(sqlite_engine, "ieee_cis", split_name="train")
    assert not channels.empty
    assert int(channels["tx_count"].sum()) == int((ieee_tx_s["split_name"] == "train").sum())

    trends = compute_relative_time_trends(sqlite_engine, "ieee_cis", bucket_seconds=86400)
    assert int(trends["tx_count"].sum()) == 180

    vel = compute_src_entity_velocity(sqlite_engine, "ieee_cis")
    # Every entity's earliest transaction must have 0 prior transactions and 0.0 prior amount
    first_per_entity = vel.groupby("src_entity_id", sort=False).first()
    assert (first_per_entity["prior_tx_count"] == 0).all()
    assert (first_per_entity["prior_total_amount"] == 0.0).all()

    e1 = compute_e1_rule_baseline(sqlite_engine, "ieee_cis", split_name="val")
    assert e1["tp"] + e1["fp"] + e1["fn"] + e1["tn"] == e1["total_rows"]

    report = generate_analytics_report(sqlite_engine, "ibm_aml")
    assert report["dataset_source"] == "ibm_aml"
    assert "e1_rule_baseline_val" in report
