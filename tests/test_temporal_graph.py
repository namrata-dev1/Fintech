"""Tests for causal [t - W, t) NetworkX graph feature extractor and ego subgraph discovery."""

from __future__ import annotations

import pandas as pd

from finsight.graph.temporal_graph import CausalGraphFeatureExtractor, extract_causal_ego_subgraph


def _toy_graph_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    # t=10: A->B
    # t=20 (tie!): A->C and C->A (simultaneous ties must NOT see each other)
    # t=30: B->A (reverse edge of t=10!)
    # t=150 (outside window W=100 from t=10): C->D
    tx_df = pd.DataFrame(
        [
            {"tx_id": "tx0", "dataset_source": "ibm_aml", "event_time_sec": 10, "src_entity_id": "A", "dst_entity_id": "B"},
            {"tx_id": "tx1", "dataset_source": "ibm_aml", "event_time_sec": 20, "src_entity_id": "A", "dst_entity_id": "C"},
            {"tx_id": "tx2", "dataset_source": "ibm_aml", "event_time_sec": 20, "src_entity_id": "C", "dst_entity_id": "A"},
            {"tx_id": "tx3", "dataset_source": "ibm_aml", "event_time_sec": 30, "src_entity_id": "B", "dst_entity_id": "A"},
            {"tx_id": "tx4", "dataset_source": "ibm_aml", "event_time_sec": 150, "src_entity_id": "A", "dst_entity_id": "B"},
        ]
    )
    edges_df = pd.DataFrame(
        [
            {"edge_id": "e0", "tx_id": "tx0", "src_entity_id": "A", "dst_entity_id": "B", "weight_amount": 100.0, "event_time_sec": 10, "edge_type": "wire"},
            {"edge_id": "e1", "tx_id": "tx1", "src_entity_id": "A", "dst_entity_id": "C", "weight_amount": 200.0, "event_time_sec": 20, "edge_type": "wire"},
            {"edge_id": "e2", "tx_id": "tx2", "src_entity_id": "C", "dst_entity_id": "A", "weight_amount": 50.0, "event_time_sec": 20, "edge_type": "wire"},
            {"edge_id": "e3", "tx_id": "tx3", "src_entity_id": "B", "dst_entity_id": "A", "weight_amount": 75.0, "event_time_sec": 30, "edge_type": "wire"},
            {"edge_id": "e4", "tx_id": "tx4", "src_entity_id": "A", "dst_entity_id": "B", "weight_amount": 300.0, "event_time_sec": 150, "edge_type": "wire"},
        ]
    )
    return tx_df, edges_df


def test_causal_graph_window_ties_and_eviction() -> None:
    tx_df, edges_df = _toy_graph_data()
    ext = CausalGraphFeatureExtractor(window_sec=100, pagerank_refresh_batches=1)
    gx = ext.transform(tx_df, edges_df)

    # tx0 (t=10): zero history
    assert float(gx.loc[0, "gx_src_tx_count_win"]) == 0.0
    assert float(gx.loc[0, "gx_src_out_degree"]) == 0.0

    # tx1 & tx2 (t=20): ties cannot see each other; both only see tx0 (A->B at t=10)
    assert float(gx.loc[1, "gx_src_tx_count_win"]) == 1.0  # A sent tx0
    assert float(gx.loc[2, "gx_src_tx_count_win"]) == 0.0  # C has no prior edges
    assert float(gx.loc[2, "gx_reverse_edge_prior"]) == 0.0  # A->C at same t=20 is invisible

    # tx3 (t=30, B->A): sees tx0 (A->B), so reverse_edge_prior == 1.0 and same_component_prior == 1.0
    assert float(gx.loc[3, "gx_reverse_edge_prior"]) == 1.0
    assert float(gx.loc[3, "gx_same_component_prior"]) == 1.0
    assert float(gx.loc[3, "gx_dst_in_degree"]) == 1.0  # A received C->A at t=20

    # tx4 (t=150, window [50, 150)): all edges at t=10,20,30 are evicted!
    assert float(gx.loc[4, "gx_src_tx_count_win"]) == 0.0
    assert float(gx.loc[4, "gx_src_amt_sum_win"]) == 0.0


def test_future_edges_do_not_affect_historical_features() -> None:
    tx_df, edges_df = _toy_graph_data()
    ext = CausalGraphFeatureExtractor(window_sec=100, pagerank_refresh_batches=1)
    gx_full = ext.transform(tx_df, edges_df)
    gx_prefix = ext.transform(tx_df.iloc[:4].copy(), edges_df.iloc[:4].copy())

    pd.testing.assert_frame_equal(gx_full.iloc[:4], gx_prefix)


def test_extract_causal_ego_subgraph_detects_cycle_and_excludes_future() -> None:
    _, edges_df = _toy_graph_data()
    # As of t=31, edges at t=10 (A->B), t=20 (A->C, C->A), t=30 (B->A) exist -> cycle!
    sub = extract_causal_ego_subgraph(edges_df, center_entity_id="A", as_of_time_sec=31, window_sec=100)
    assert sub.has_directed_cycle is True
    assert "directed_cycle_detected" in sub.suspicious_flags
    assert sub.node_count == 3

    # As of t=20, t=20 and t=30 edges are excluded (strictly < 20), so only A->B exists -> no cycle
    sub_early = extract_causal_ego_subgraph(edges_df, center_entity_id="A", as_of_time_sec=20, window_sec=100)
    assert sub_early.has_directed_cycle is False
    assert sub_early.edge_count == 1
