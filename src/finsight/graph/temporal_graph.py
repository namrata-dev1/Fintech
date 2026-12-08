"""Causal [t - W, t) NetworkX transaction graph feature extractor and motif discovery."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

GRAPH_FEATURE_COLUMNS: tuple[str, ...] = (
    "gx_src_out_degree",
    "gx_src_in_degree",
    "gx_dst_in_degree",
    "gx_dst_out_degree",
    "gx_src_tx_count_win",
    "gx_src_amt_sum_win",
    "gx_dst_tx_count_win",
    "gx_pair_tx_count_win",
    "gx_src_component_size",
    "gx_same_component_prior",
    "gx_reverse_edge_prior",
    "gx_src_clustering",
    "gx_src_pagerank",
)


@dataclass
class SuspiciousSubgraphSummary:
    """Structured NetworkX motif and 2-hop neighborhood summary for an entity/transaction."""

    center_entity_id: str
    as_of_time_sec: int
    window_sec: int
    node_count: int
    edge_count: int
    component_size: int
    fan_in_degree: int
    fan_out_degree: int
    has_directed_cycle: bool
    suspicious_flags: list[str]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]


class CausalGraphFeatureExtractor:
    """Computes strictly causal [t - W, t) NetworkX features without future or tie leakage.

    Maintains a sliding-window directed multigraph and undirected simple projection.
    At any transaction timestamp `t`:
      1. Edges with `tau < t - window_sec` are evicted.
      2. Features are queried strictly from edges with `t - window_sec <= tau < t`.
      3. Edges emitted at `t` are inserted only AFTER all queries at `t` finish.
    """

    def __init__(
        self,
        window_sec: int = 7 * 86400,
        pagerank_refresh_batches: int = 25,
    ) -> None:
        if window_sec <= 0:
            raise ValueError("window_sec must be positive.")
        self.window_sec = window_sec
        self.pagerank_refresh_batches = max(1, pagerank_refresh_batches)

    def transform(
        self,
        transactions_df: pd.DataFrame,
        edges_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute causal graph features row-aligned to `transactions_df`."""
        if transactions_df.empty:
            return pd.DataFrame(columns=list(GRAPH_FEATURE_COLUMNS))

        n_sources = transactions_df["dataset_source"].nunique()
        if n_sources != 1:
            raise ValueError("CausalGraphFeatureExtractor requires a single isolated dataset_source.")

        # Index edges by tx_id and preserve chronological order
        edges_by_tx: dict[str, list[tuple[str, str, float]]] = {}
        for row in edges_df.itertuples(index=False):
            edges_by_tx.setdefault(str(row.tx_id), []).append(
                (str(row.src_entity_id), str(row.dst_entity_id), float(row.weight_amount))
            )

        # Process transactions grouped by timestamp in strict ascending order
        tx_work = transactions_df[["tx_id", "event_time_sec", "src_entity_id", "dst_entity_id"]].copy()
        tx_work["orig_idx"] = np.arange(len(tx_work), dtype=np.int64)
        tx_work = tx_work.sort_values(["event_time_sec", "orig_idx"], kind="mergesort")

        di_graph = nx.DiGraph()
        undir_graph = nx.Graph()
        active_edges: deque[tuple[int, str, str, float]] = deque()
        pair_counts: dict[tuple[str, str], int] = {}
        edge_amt_sums: dict[tuple[str, str], float] = {}
        edge_mult: dict[tuple[str, str], int] = {}
        src_tx_counts: dict[str, int] = {}
        src_amt_sums: dict[str, float] = {}
        dst_tx_counts: dict[str, int] = {}

        out_matrix = np.zeros((len(tx_work), len(GRAPH_FEATURE_COLUMNS)), dtype=np.float32)
        cached_pagerank: dict[str, float] = {}
        cached_components: dict[str, int] = {}
        dirty_components = False
        batch_counter = 0

        def _evict_before(cutoff_t: int) -> bool:
            changed = False
            while active_edges and active_edges[0][0] < cutoff_t:
                _, u, v, amt = active_edges.popleft()
                changed = True
                pair = (u, v)
                pair_counts[pair] = pair_counts.get(pair, 1) - 1
                if pair_counts[pair] <= 0:
                    pair_counts.pop(pair, None)

                src_tx_counts[u] = src_tx_counts.get(u, 1) - 1
                if src_tx_counts[u] <= 0:
                    src_tx_counts.pop(u, None)

                src_amt_sums[u] = max(0.0, src_amt_sums.get(u, 0.0) - amt)
                if src_amt_sums[u] <= 1e-9 and u not in src_tx_counts:
                    src_amt_sums.pop(u, None)

                dst_tx_counts[v] = dst_tx_counts.get(v, 1) - 1
                if dst_tx_counts[v] <= 0:
                    dst_tx_counts.pop(v, None)

                edge_mult[pair] = edge_mult.get(pair, 1) - 1
                edge_amt_sums[pair] = max(0.0, edge_amt_sums.get(pair, 0.0) - amt)
                if edge_mult[pair] <= 0:
                    edge_mult.pop(pair, None)
                    edge_amt_sums.pop(pair, None)
                    if di_graph.has_edge(u, v):
                        di_graph.remove_edge(u, v)
                    # Check if reverse edge exists before removing undirected edge
                    if (v, u) not in edge_mult and undir_graph.has_edge(u, v):
                        undir_graph.remove_edge(u, v)
                else:
                    di_graph[u][v]["weight"] = edge_amt_sums[pair]

                for node in (u, v):
                    if di_graph.has_node(node) and di_graph.degree(node) == 0:
                        di_graph.remove_node(node)
                    if undir_graph.has_node(node) and undir_graph.degree(node) == 0:
                        undir_graph.remove_node(node)
            return changed

        def _refresh_components() -> None:
            nonlocal cached_components, dirty_components
            if len(undir_graph) == 0:
                cached_components = {}
            else:
                comp_map: dict[str, int] = {}
                for comp in nx.connected_components(undir_graph):
                    sz = len(comp)
                    for node in comp:
                        comp_map[node] = sz
                cached_components = comp_map
            dirty_components = False

        def _refresh_pagerank() -> None:
            nonlocal cached_pagerank
            if len(di_graph) == 0:
                cached_pagerank = {}
                return
            try:
                cached_pagerank = nx.pagerank(di_graph, alpha=0.85, max_iter=50, tol=1e-4)
            except nx.PowerIterationFailedConvergence:
                cached_pagerank = {n: 1.0 / len(di_graph) for n in di_graph.nodes}

        # Iterate grouped by exact event_time_sec so simultaneous ties cannot leak to each other
        for current_t, grp in tx_work.groupby("event_time_sec", sort=False):
            t_int = int(current_t)
            evicted = _evict_before(t_int - self.window_sec)
            if evicted or dirty_components:
                _refresh_components()
            if evicted or (batch_counter % self.pagerank_refresh_batches == 0):
                _refresh_pagerank()
            batch_counter += 1

            # Step A: Query strictly prior graph [t - W, t) for all rows at t_int
            for row in grp.itertuples(index=False):
                orig_i = int(row.orig_idx)
                src = str(row.src_entity_id)
                dst = str(row.dst_entity_id) if row.dst_entity_id is not None and pd.notna(row.dst_entity_id) else ""

                src_out = float(di_graph.out_degree(src)) if di_graph.has_node(src) else 0.0
                src_in = float(di_graph.in_degree(src)) if di_graph.has_node(src) else 0.0
                dst_in = float(di_graph.in_degree(dst)) if (dst and di_graph.has_node(dst)) else 0.0
                dst_out = float(di_graph.out_degree(dst)) if (dst and di_graph.has_node(dst)) else 0.0

                src_cnt = float(src_tx_counts.get(src, 0))
                src_amt = float(src_amt_sums.get(src, 0.0))
                dst_cnt = float(dst_tx_counts.get(dst, 0)) if dst else 0.0
                pair_cnt = float(pair_counts.get((src, dst), 0)) if dst else 0.0

                comp_size = float(cached_components.get(src, 1))
                same_comp = (
                    1.0
                    if (
                        dst
                        and undir_graph.has_node(src)
                        and undir_graph.has_node(dst)
                        and nx.has_path(undir_graph, src, dst)
                    )
                    else 0.0
                )
                rev_prior = 1.0 if (dst and (dst, src) in edge_mult) else 0.0
                clust = float(nx.clustering(undir_graph, src)) if undir_graph.has_node(src) else 0.0
                pr = float(cached_pagerank.get(src, 0.0))

                out_matrix[orig_i, :] = [
                    src_out,
                    src_in,
                    dst_in,
                    dst_out,
                    src_cnt,
                    src_amt,
                    dst_cnt,
                    pair_cnt,
                    comp_size,
                    same_comp,
                    rev_prior,
                    clust,
                    pr,
                ]

            # Step B: Insert all edges emitted at t_int AFTER querying
            for row in grp.itertuples(index=False):
                tx_id = str(row.tx_id)
                for u, v, amt in edges_by_tx.get(tx_id, []):
                    active_edges.append((t_int, u, v, amt))
                    pair = (u, v)
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
                    src_tx_counts[u] = src_tx_counts.get(u, 0) + 1
                    src_amt_sums[u] = src_amt_sums.get(u, 0.0) + amt
                    dst_tx_counts[v] = dst_tx_counts.get(v, 0) + 1

                    edge_mult[pair] = edge_mult.get(pair, 0) + 1
                    edge_amt_sums[pair] = edge_amt_sums.get(pair, 0.0) + amt
                    di_graph.add_edge(u, v, weight=edge_amt_sums[pair])
                    undir_graph.add_edge(u, v)
                    dirty_components = True

        return pd.DataFrame(out_matrix, columns=list(GRAPH_FEATURE_COLUMNS), index=transactions_df.index)


def extract_causal_ego_subgraph(
    edges_df: pd.DataFrame,
    center_entity_id: str,
    as_of_time_sec: int,
    window_sec: int = 7 * 86400,
    hops: int = 2,
    fan_in_threshold: int = 4,
    fan_out_threshold: int = 4,
) -> SuspiciousSubgraphSummary:
    """Extract a 1-to-2 hop causal NetworkX ego subgraph strictly over [as_of - W, as_of)."""
    lower_t = as_of_time_sec - window_sec
    mask = (edges_df["event_time_sec"] >= lower_t) & (edges_df["event_time_sec"] < as_of_time_sec)
    hist_edges = edges_df.loc[mask]

    di_graph = nx.DiGraph()
    for row in hist_edges.itertuples(index=False):
        u = str(row.src_entity_id)
        v = str(row.dst_entity_id)
        amt = float(row.weight_amount)
        if di_graph.has_edge(u, v):
            di_graph[u][v]["weight"] += amt
            di_graph[u][v]["count"] += 1
        else:
            di_graph.add_edge(u, v, weight=amt, count=1, edge_type=str(row.edge_type))

    if not di_graph.has_node(center_entity_id):
        return SuspiciousSubgraphSummary(
            center_entity_id=center_entity_id,
            as_of_time_sec=as_of_time_sec,
            window_sec=window_sec,
            node_count=1,
            edge_count=0,
            component_size=1,
            fan_in_degree=0,
            fan_out_degree=0,
            has_directed_cycle=False,
            suspicious_flags=[],
            nodes=[{"id": center_entity_id, "is_center": True, "in_degree": 0, "out_degree": 0}],
            edges=[],
        )

    ego = nx.ego_graph(di_graph.to_undirected(), center_entity_id, radius=hops)
    sub_di = di_graph.subgraph(ego.nodes).copy()

    undir_full = di_graph.to_undirected()
    comp_size = len(nx.node_connected_component(undir_full, center_entity_id))
    fan_in = int(di_graph.in_degree(center_entity_id))
    fan_out = int(di_graph.out_degree(center_entity_id))

    has_cycle = False
    try:
        # Check bounded short cycles within the ego subgraph
        for _ in nx.simple_cycles(sub_di, length_bound=4):
            has_cycle = True
            break
    except Exception:
        has_cycle = False

    flags: list[str] = []
    if fan_in >= fan_in_threshold:
        flags.append(f"high_fan_in:{fan_in}")
    if fan_out >= fan_out_threshold:
        flags.append(f"high_fan_out:{fan_out}")
    if has_cycle:
        flags.append("directed_cycle_detected")
    if comp_size >= 6:
        flags.append(f"dense_component_size:{comp_size}")

    nodes_out = [
        {
            "id": str(n),
            "is_center": n == center_entity_id,
            "in_degree": int(sub_di.in_degree(n)),
            "out_degree": int(sub_di.out_degree(n)),
        }
        for n in sorted(sub_di.nodes)
    ]
    edges_out = [
        {
            "source": str(u),
            "target": str(v),
            "weight": round(float(d.get("weight", 0.0)), 4),
            "count": int(d.get("count", 1)),
            "edge_type": str(d.get("edge_type", "")),
        }
        for u, v, d in sorted(sub_di.edges(data=True))
    ]

    return SuspiciousSubgraphSummary(
        center_entity_id=center_entity_id,
        as_of_time_sec=as_of_time_sec,
        window_sec=window_sec,
        node_count=len(nodes_out),
        edge_count=len(edges_out),
        component_size=comp_size,
        fan_in_degree=fan_in,
        fan_out_degree=fan_out,
        has_directed_cycle=has_cycle,
        suspicious_flags=flags,
        nodes=nodes_out,
        edges=edges_out,
    )
