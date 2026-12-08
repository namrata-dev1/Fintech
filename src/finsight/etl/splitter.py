"""Tie-safe strict chronological dataset splitter with optional embargo gap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitSummary:
    """Summary metadata of chronological partition boundaries."""

    total_input_rows: int
    kept_rows: int
    dropped_embargo_rows: int
    train_rows: int
    val_rows: int
    test_rows: int
    train_max_time_sec: int
    val_min_time_sec: int
    val_max_time_sec: int
    test_min_time_sec: int


def _advance_past_ties(times: np.ndarray, idx: int) -> int:
    """Move split boundary forward so identical timestamps never straddle two splits."""
    n = len(times)
    if idx <= 0 or idx >= n:
        return idx
    boundary_t = times[idx - 1]
    while idx < n and times[idx] == boundary_t:
        idx += 1
    return idx


def assign_chronological_splits(
    transactions_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    features_df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    embargo_sec: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitSummary]:
    """Partition chronologically ordered data into strictly non-overlapping train/val/test splits.

    Guarantees:
      - No timestamp ties straddle any split boundary.
      - max(train.event_time_sec) + embargo_sec < min(val.event_time_sec) when embargo_sec > 0,
        or max(train.event_time_sec) < min(val.event_time_sec) when embargo_sec == 0.
      - Same guarantee between val and test.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    if len(transactions_df) != len(features_df):
        raise ValueError("transactions_df and features_df must remain row-aligned.")
    if len(transactions_df) < 10:
        raise ValueError("Need at least 10 rows to create train/val/test splits.")

    # Align and sort deterministically before computing split boundaries
    order = np.lexsort(
        (
            transactions_df["tx_id"].astype(str).to_numpy(),
            transactions_df["event_time_sec"].to_numpy(dtype=np.int64),
        )
    )
    tx_sorted = transactions_df.iloc[order].reset_index(drop=True)
    feat_sorted = features_df.iloc[order].reset_index(drop=True)

    times = tx_sorted["event_time_sec"].to_numpy(dtype=np.int64)
    n = len(times)

    raw_train_end = int(np.floor(n * train_ratio))
    train_end = _advance_past_ties(times, raw_train_end)
    if train_end >= n - 2:
        raise ValueError("Insufficient distinct timestamps to allocate val and test splits.")

    train_max_t = int(times[train_end - 1])
    val_start_cutoff = train_max_t + embargo_sec

    # First index strictly after train_max_t + embargo_sec
    val_start = int(np.searchsorted(times, val_start_cutoff, side="right"))
    if val_start >= n - 1:
        raise ValueError("Embargo window leaves insufficient rows for val/test.")

    remaining = n - val_start
    raw_val_len = max(1, int(np.floor(remaining * (val_ratio / (val_ratio + test_ratio)))))
    val_end = _advance_past_ties(times, val_start + raw_val_len)
    if val_end >= n:
        raise ValueError("Insufficient distinct timestamps after val split for test split.")

    val_max_t = int(times[val_end - 1])
    test_start_cutoff = val_max_t + embargo_sec
    test_start = int(np.searchsorted(times, test_start_cutoff, side="right"))
    if test_start >= n:
        raise ValueError("Embargo window leaves zero rows for test split.")

    split_labels = np.full(n, "__EMBARGO__", dtype=object)
    split_labels[:train_end] = "train"
    split_labels[val_start:val_end] = "val"
    split_labels[test_start:] = "test"

    keep_mask = split_labels != "__EMBARGO__"
    dropped_embargo = int((~keep_mask).sum())

    tx_out = tx_sorted.loc[keep_mask].copy().reset_index(drop=True)
    tx_out["split_name"] = split_labels[keep_mask]
    feat_out = feat_sorted.loc[keep_mask].copy().reset_index(drop=True)

    # Propagate split_name strictly by tx_id to graph_edges
    tx_split_map = tx_out.set_index("tx_id")["split_name"]
    edges_out = edges_df.copy()
    edges_out["split_name"] = edges_out["tx_id"].map(tx_split_map)
    edges_out = edges_out.dropna(subset=["split_name"]).reset_index(drop=True)

    summary = SplitSummary(
        total_input_rows=n,
        kept_rows=len(tx_out),
        dropped_embargo_rows=dropped_embargo,
        train_rows=int((tx_out["split_name"] == "train").sum()),
        val_rows=int((tx_out["split_name"] == "val").sum()),
        test_rows=int((tx_out["split_name"] == "test").sum()),
        train_max_time_sec=int(tx_out.loc[tx_out["split_name"] == "train", "event_time_sec"].max()),
        val_min_time_sec=int(tx_out.loc[tx_out["split_name"] == "val", "event_time_sec"].min()),
        val_max_time_sec=int(tx_out.loc[tx_out["split_name"] == "val", "event_time_sec"].max()),
        test_min_time_sec=int(tx_out.loc[tx_out["split_name"] == "test", "event_time_sec"].min()),
    )
    return tx_out, edges_out, feat_out, summary
