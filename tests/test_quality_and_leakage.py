"""Tests for data quality and leakage validation guards (positive and negative cases)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from finsight.data.ingestion import ingest_ibm_aml, ingest_ieee_cis
from finsight.etl.preprocess import TabularPreprocessor
from finsight.etl.splitter import assign_chronological_splits
from finsight.validation.leakage import validate_no_leakage
from finsight.validation.quality import validate_data_quality


def _prepare_clean_ieee(ieee_sample_paths: tuple[Path, Path]):
    tx_path, id_path = ieee_sample_paths
    bundle = ingest_ieee_cis(tx_path, id_path, max_rows=150)
    tx_s, edges_s, feat_s, _ = assign_chronological_splits(
        bundle.transactions, bundle.graph_edges, bundle.features
    )
    prep = TabularPreprocessor(max_numeric_features=8, max_categorical_features=4)
    preprocessed = prep.fit_transform_splits(feat_s, tx_s)
    return bundle, tx_s, edges_s, feat_s, prep, preprocessed


def test_quality_and_leakage_pass_on_clean_ieee(ieee_sample_paths: tuple[Path, Path]) -> None:
    bundle, tx_s, edges_s, feat_s, prep, preprocessed = _prepare_clean_ieee(ieee_sample_paths)
    q_rep = validate_data_quality(tx_s, bundle.entities, edges_s, feat_s, raise_on_error=True)
    l_rep = validate_no_leakage(
        tx_s, edges_s, preprocessed=preprocessed, preprocessor=prep, raise_on_error=True
    )
    assert q_rep.passed
    assert l_rep.passed


def test_leakage_catches_mixed_datasets(
    ieee_sample_paths: tuple[Path, Path],
    ibm_sample_path: Path,
) -> None:
    _, tx_ieee, _, _, _, _ = _prepare_clean_ieee(ieee_sample_paths)
    ibm_bundle = ingest_ibm_aml(ibm_sample_path, max_rows=60)
    tx_ibm, _, _, _ = assign_chronological_splits(
        ibm_bundle.transactions, ibm_bundle.graph_edges, ibm_bundle.features
    )
    mixed = pd.concat([tx_ieee, tx_ibm], ignore_index=True)

    with pytest.raises(AssertionError, match="Mixed dataset_source"):
        validate_no_leakage(mixed, raise_on_error=True)


def test_leakage_catches_temporal_boundary_violation(ieee_sample_paths: tuple[Path, Path]) -> None:
    _, tx_s, _, _, _, _ = _prepare_clean_ieee(ieee_sample_paths)
    corrupted = tx_s.copy()
    # Swap a future test timestamp into train split
    first_train_idx = corrupted.index[corrupted["split_name"] == "train"][0]
    corrupted.loc[first_train_idx, "event_time_sec"] = int(corrupted["event_time_sec"].max()) + 100

    with pytest.raises(AssertionError, match="Chronological/embargo violation"):
        validate_no_leakage(corrupted, raise_on_error=True)


def test_leakage_catches_future_graph_edge(ieee_sample_paths: tuple[Path, Path]) -> None:
    _, tx_s, edges_s, _, _, _ = _prepare_clean_ieee(ieee_sample_paths)
    bad_edges = edges_s.copy()
    train_edge_idx = bad_edges.index[bad_edges["split_name"] == "train"][0]
    bad_edges.loc[train_edge_idx, "event_time_sec"] = int(tx_s["event_time_sec"].max()) + 500

    with pytest.raises(AssertionError, match="Graph edge timestamp"):
        validate_no_leakage(tx_s, edges_df=bad_edges, raise_on_error=True)


def test_leakage_catches_scaler_fit_on_all_splits(ieee_sample_paths: tuple[Path, Path]) -> None:
    _, tx_s, edges_s, feat_s, _, _ = _prepare_clean_ieee(ieee_sample_paths)
    # Intentionally leak by fitting preprocessor on train+val+test together!
    leaked_prep = TabularPreprocessor(max_numeric_features=8, max_categorical_features=4).fit(feat_s)
    from finsight.etl.preprocess import PreprocessedSplits

    tr = tx_s["split_name"] == "train"
    va = tx_s["split_name"] == "val"
    te = tx_s["split_name"] == "test"
    leaked_splits = PreprocessedSplits(
        X_train=leaked_prep.transform(feat_s.loc[tr].reset_index(drop=True)),
        y_train=tx_s.loc[tr, "is_fraud"].reset_index(drop=True),
        X_val=leaked_prep.transform(feat_s.loc[va].reset_index(drop=True)),
        y_val=tx_s.loc[va, "is_fraud"].reset_index(drop=True),
        X_test=leaked_prep.transform(feat_s.loc[te].reset_index(drop=True)),
        y_test=tx_s.loc[te, "is_fraud"].reset_index(drop=True),
        feature_names=leaked_prep.output_feature_names_,
        numeric_cols=leaked_prep.numeric_cols_,
        categorical_cols=leaked_prep.categorical_cols_,
    )
    with pytest.raises(AssertionError, match="Preprocessor scaler mismatch"):
        validate_no_leakage(
            tx_s, edges_s, preprocessed=leaked_splits, preprocessor=leaked_prep, raise_on_error=True
        )
