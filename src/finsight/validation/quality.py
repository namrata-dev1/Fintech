"""Data quality validation preserving IEEE-CIS and IBM AML semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class QualityReport:
    """Structured data quality audit summary."""

    dataset_source: str
    row_count: int
    entity_count: int
    edge_count: int
    duplicate_tx_ids: int
    negative_amounts: int
    invalid_labels: int
    semantic_violations: int
    missing_rates: dict[str, float]
    split_counts: dict[str, int]
    fraud_rate_by_split: dict[str, float]
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def validate_data_quality(
    transactions_df: pd.DataFrame,
    entities_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    features_df: pd.DataFrame | None = None,
    raise_on_error: bool = True,
) -> QualityReport:
    """Validate canonical schema integrity, semantics, nulls, duplicates, and domain bounds."""
    errors: list[str] = []

    if transactions_df.empty:
        raise ValueError("transactions_df is empty.")

    sources = transactions_df["dataset_source"].dropna().unique().tolist()
    dataset_source = sources[0] if len(sources) == 1 else "MIXED"
    if len(sources) != 1:
        errors.append(f"Expected exactly 1 dataset_source, found: {sources}")

    dup_tx = int(transactions_df["tx_id"].duplicated().sum())
    if dup_tx > 0:
        errors.append(f"Found {dup_tx} duplicate tx_id rows.")

    neg_amt = int((pd.to_numeric(transactions_df["amount"], errors="coerce") < 0).sum())
    null_amt = int(transactions_df["amount"].isna().sum())
    if neg_amt > 0 or null_amt > 0:
        errors.append(f"Invalid amounts: negative={neg_amt}, null={null_amt}")

    invalid_labels = int((~transactions_df["is_fraud"].isin([0, 1])).sum())
    if invalid_labels > 0:
        errors.append(f"Found {invalid_labels} invalid is_fraud labels outside {{0, 1}}.")

    # Dataset-specific temporal semantics
    semantic_violations = 0
    if dataset_source == "ieee_cis":
        bad_sem = int((transactions_df["time_semantics"] != "relative_seconds").sum())
        bad_ts = int(transactions_df["event_ts"].notna().sum())
        semantic_violations = bad_sem + bad_ts
        if bad_sem > 0:
            errors.append(f"IEEE-CIS has {bad_sem} rows without time_semantics='relative_seconds'.")
        if bad_ts > 0:
            errors.append(
                f"IEEE-CIS TransactionDT is relative time; found {bad_ts} rows with non-null event_ts."
            )
    elif dataset_source == "ibm_aml":
        bad_sem = int((transactions_df["time_semantics"] != "calendar_timestamp").sum())
        bad_ts = int(transactions_df["event_ts"].isna().sum())
        semantic_violations = bad_sem + bad_ts
        if bad_sem > 0:
            errors.append(f"IBM AML has {bad_sem} rows without time_semantics='calendar_timestamp'.")
        if bad_ts > 0:
            errors.append(f"IBM AML requires calendar timestamps; found {bad_ts} null event_ts rows.")

    # Foreign key consistency between transactions/edges and entities
    known_entities = set(entities_df["entity_id"].astype(str))
    missing_src = set(transactions_df["src_entity_id"].astype(str)) - known_entities
    if missing_src:
        errors.append(f"Found {len(missing_src)} src_entity_id values missing from entities_df.")

    if not edges_df.empty:
        missing_edge_tx = set(edges_df["tx_id"].astype(str)) - set(transactions_df["tx_id"].astype(str))
        if missing_edge_tx:
            errors.append(f"Found {len(missing_edge_tx)} graph edges referencing missing tx_id.")

    missing_rates: dict[str, float] = {}
    if features_df is not None and not features_df.empty:
        missing_rates = {
            str(col): round(float(features_df[col].isna().mean()), 4) for col in features_df.columns
        }

    split_counts: dict[str, int] = {}
    fraud_rate_by_split: dict[str, float] = {}
    if "split_name" in transactions_df.columns:
        for split_val, grp in transactions_df.groupby("split_name", sort=False):
            split_counts[str(split_val)] = int(len(grp))
            fraud_rate_by_split[str(split_val)] = round(float(grp["is_fraud"].mean()), 6)

    report = QualityReport(
        dataset_source=dataset_source,
        row_count=int(len(transactions_df)),
        entity_count=int(len(entities_df)),
        edge_count=int(len(edges_df)),
        duplicate_tx_ids=dup_tx,
        negative_amounts=neg_amt,
        invalid_labels=invalid_labels,
        semantic_violations=semantic_violations,
        missing_rates=missing_rates,
        split_counts=split_counts,
        fraud_rate_by_split=fraud_rate_by_split,
        errors=errors,
    )

    if raise_on_error and not report.passed:
        raise ValueError("Data quality validation failed:\n- " + "\n- ".join(report.errors))
    return report
