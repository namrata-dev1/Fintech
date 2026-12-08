"""Tests for IEEE-CIS & IBM AML ingestion, tie-safe splitting, and Phase 2 ETL pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from finsight.config import Phase2Config, PreprocessConfig, SplitConfig
from finsight.data.ingestion import ingest_dataset, ingest_ibm_aml, ingest_ieee_cis
from finsight.etl.pipeline import run_phase2_etl
from finsight.etl.splitter import assign_chronological_splits


def test_ieee_cis_ingestion_preserves_left_join_and_relative_time(
    ieee_sample_paths: tuple[Path, Path],
) -> None:
    tx_path, id_path = ieee_sample_paths
    bundle = ingest_ieee_cis(tx_path, id_path, max_rows=200, chunk_size=100)

    assert bundle.dataset_source == "ieee_cis"
    assert len(bundle.transactions) == 200
    assert (bundle.transactions["time_semantics"] == "relative_seconds").all()
    assert bundle.transactions["event_ts"].isna().all()
    assert "isFraud" not in bundle.features.columns
    assert "TransactionDT" not in bundle.features.columns
    assert bundle.transactions["event_time_sec"].is_monotonic_increasing


def test_ibm_aml_preserves_bank_account_uniqueness(tmp_path: Path) -> None:
    csv_path = tmp_path / "ibm.csv"
    df = pd.DataFrame(
        [
            {
                "Timestamp": "2022/09/01 00:00",
                "From Bank": "001",
                "Account": "800001",
                "To Bank": "002",
                "Account.1": "800001",  # Same account number, different bank!
                "Amount Received": 100.0,
                "Receiving Currency": "US Dollar",
                "Amount Paid": 100.0,
                "Payment Currency": "US Dollar",
                "Payment Format": "Wire",
                "Is Laundering": 0,
            }
        ]
    )
    df.to_csv(csv_path, index=False)

    bundle = ingest_ibm_aml(csv_path)
    assert len(bundle.entities) == 2
    assert bundle.transactions.loc[0, "src_entity_id"] == "ibm_aml:account:001:800001"
    assert bundle.transactions.loc[0, "dst_entity_id"] == "ibm_aml:account:002:800001"
    assert (bundle.transactions["time_semantics"] == "calendar_timestamp").all()
    assert bundle.transactions["event_ts"].notna().all()


def test_ibm_aml_rejects_identity_csv(ibm_sample_path: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="identity_csv"):
        ingest_dataset("ibm_aml", ibm_sample_path, identity_csv=tmp_path / "dummy.csv")


def test_tie_safe_chronological_splitter_and_embargo() -> None:
    # Construct tied timestamps right at 60% boundary (index 5 & 6 share time=100)
    times = [10, 20, 30, 40, 50, 100, 100, 200, 300, 450]
    tx_df = pd.DataFrame(
        {
            "tx_id": [f"ieee_cis:{i}" for i in range(10)],
            "event_time_sec": times,
            "is_fraud": [0] * 10,
        }
    )
    edges_df = pd.DataFrame(
        {
            "edge_id": [f"e:{i}" for i in range(10)],
            "tx_id": [f"ieee_cis:{i}" for i in range(10)],
            "event_time_sec": times,
        }
    )
    feat_df = pd.DataFrame({"amt": [float(i + 1) for i in range(10)]})

    tx_s, edges_s, _, summary = assign_chronological_splits(
        tx_df, edges_df, feat_df, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, embargo_sec=0
    )
    tr_max = tx_s.loc[tx_s["split_name"] == "train", "event_time_sec"].max()
    va_min = tx_s.loc[tx_s["split_name"] == "val", "event_time_sec"].min()
    va_max = tx_s.loc[tx_s["split_name"] == "val", "event_time_sec"].max()
    te_min = tx_s.loc[tx_s["split_name"] == "test", "event_time_sec"].min()
    assert tr_max < va_min
    assert va_max < te_min
    assert summary.train_rows == 7  # Both time=100 rows kept together in train
    assert len(edges_s) == 10

    # With embargo_sec=100 after train_max=100, time=200 falls in embargo gap (100, 200] and is dropped
    tx_emb, edges_emb, _, emb_summary = assign_chronological_splits(
        tx_df, edges_df, feat_df, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, embargo_sec=100
    )
    assert emb_summary.dropped_embargo_rows >= 1
    assert 200 not in set(tx_emb["event_time_sec"])
    assert len(edges_emb) == len(tx_emb)
    assert emb_summary.val_min_time_sec - emb_summary.train_max_time_sec > 100
    assert emb_summary.test_min_time_sec - emb_summary.val_max_time_sec > 100


def test_end_to_end_phase2_etl_ieee_and_ibm(
    ieee_sample_paths: tuple[Path, Path],
    ibm_sample_path: Path,
    tmp_path: Path,
) -> None:
    ieee_tx, ieee_id = ieee_sample_paths
    out_dir = tmp_path / "processed"

    cfg_ieee = Phase2Config(
        dataset_source="ieee_cis",
        transaction_csv=ieee_tx,
        identity_csv=ieee_id,
        output_dir=out_dir,
        split=SplitConfig(),
        preprocess=PreprocessConfig(max_numeric_features=10, max_categorical_features=5),
    )
    res_ieee, prep_ieee = run_phase2_etl(cfg_ieee, persist_artifacts=True, load_db=False)
    assert res_ieee.quality_report.passed
    assert res_ieee.leakage_report.passed
    assert (out_dir / "ieee_cis" / "train.parquet").exists()
    manifest = json.loads((out_dir / "ieee_cis" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["leakage_passed"] is True
    assert len(prep_ieee.X_train) == res_ieee.split_summary.train_rows

    cfg_ibm = Phase2Config(
        dataset_source="ibm_aml",
        transaction_csv=ibm_sample_path,
        output_dir=out_dir,
        db_url=f"sqlite:///{tmp_path / 'etl_ibm.db'}",
    )
    res_ibm, _ = run_phase2_etl(cfg_ibm, persist_artifacts=True, load_db=True)
    assert res_ibm.quality_report.passed
    assert res_ibm.leakage_report.passed
    assert res_ibm.db_counts is not None
    assert res_ibm.db_counts["transactions_inserted"] == res_ibm.split_summary.kept_rows
