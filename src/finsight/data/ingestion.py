"""Hardware-friendly dataset ingestion into canonical FinSight schemas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from finsight.models.canonical import FORBIDDEN_FEATURE_KEYS, DatasetSource

IEEE_CORE_COLS = {
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
}

IBM_CORE_COLS = {
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
}


@dataclass
class CanonicalDatasetBundle:
    """In-memory canonical representation for a single isolated dataset_source."""

    dataset_source: DatasetSource
    transactions: pd.DataFrame
    entities: pd.DataFrame
    graph_edges: pd.DataFrame
    features: pd.DataFrame


def _clean_json_dict(raw: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if k in FORBIDDEN_FEATURE_KEYS:
            continue
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            continue
        if isinstance(v, (np.integer,)):
            cleaned[k] = int(v)
        elif isinstance(v, (np.floating,)):
            cleaned[k] = float(v)
        else:
            cleaned[k] = v
    return cleaned


def _str_or_none(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    return s if s and s.lower() != "nan" else None


def _build_entities_df(
    dataset_source: DatasetSource,
    entity_records: list[tuple[str, str, str, int, dict[str, Any]]],
) -> pd.DataFrame:
    """Deduplicate entities preserving earliest seen event_time_sec."""
    if not entity_records:
        return pd.DataFrame(
            columns=[
                "entity_id",
                "dataset_source",
                "entity_key",
                "entity_type",
                "first_seen_time_sec",
                "metadata",
            ]
        )
    df = pd.DataFrame(
        entity_records,
        columns=["entity_id", "entity_key", "entity_type", "first_seen_time_sec", "metadata"],
    )
    df["dataset_source"] = dataset_source
    df = df.sort_values(["first_seen_time_sec", "entity_id"], kind="mergesort")
    df = df.drop_duplicates(subset=["entity_id"], keep="first").reset_index(drop=True)
    return df[
        [
            "entity_id",
            "dataset_source",
            "entity_key",
            "entity_type",
            "first_seen_time_sec",
            "metadata",
        ]
    ]


def _read_csv_bounded(
    path: Path,
    max_rows: int | None,
    chunk_size: int,
    dtype: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read CSV in memory-bounded chunks up to max_rows."""
    if max_rows is None:
        chunks = pd.read_csv(path, chunksize=chunk_size, low_memory=False, dtype=dtype)
        return pd.concat(chunks, ignore_index=True)

    collected: list[pd.DataFrame] = []
    remaining = max_rows
    for chunk in pd.read_csv(path, chunksize=min(chunk_size, max_rows), low_memory=False, dtype=dtype):
        if len(chunk) >= remaining:
            collected.append(chunk.iloc[:remaining].copy())
            break
        collected.append(chunk)
        remaining -= len(chunk)
    return pd.concat(collected, ignore_index=True) if collected else pd.DataFrame()


def ingest_ieee_cis(
    transaction_csv: str | Path,
    identity_csv: str | Path | None = None,
    max_rows: int | None = None,
    chunk_size: int = 50000,
) -> CanonicalDatasetBundle:
    """Ingest IEEE-CIS transaction + optional identity tables preserving relative TransactionDT."""
    tx_path = Path(transaction_csv)
    tx_raw = _read_csv_bounded(tx_path, max_rows=max_rows, chunk_size=chunk_size)

    required = {"TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "isFraud"}
    missing_req = required - set(tx_raw.columns)
    if missing_req:
        raise ValueError(f"IEEE-CIS transaction CSV missing required columns: {sorted(missing_req)}")

    if identity_csv is not None and Path(identity_csv).exists():
        id_raw = pd.read_csv(identity_csv, low_memory=False)
        if "TransactionID" not in id_raw.columns:
            raise ValueError("IEEE-CIS identity CSV missing TransactionID.")
        # Left join preserves all transactions; only matching IDs receive device/network attributes
        id_raw = id_raw.drop_duplicates(subset=["TransactionID"], keep="first")
        merged = tx_raw.merge(id_raw, on="TransactionID", how="left", suffixes=("", "_id"))
    else:
        merged = tx_raw.copy()

    # Deterministic chronological sort on relative seconds, breaking ties by TransactionID
    merged["TransactionDT"] = pd.to_numeric(merged["TransactionDT"], errors="raise").astype("int64")
    merged = merged.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)

    # Extract raw feature table strictly excluding target and raw ID/timestamp identifiers
    exclude_from_features = {"TransactionID", "isFraud", "TransactionDT"}
    feature_cols = [c for c in merged.columns if c not in exclude_from_features]
    features_df = merged[feature_cols].copy()

    tx_rows: list[dict[str, Any]] = []
    entity_records: list[tuple[str, str, str, int, dict[str, Any]]] = []
    edge_rows: list[dict[str, Any]] = []

    payload_cols = [
        c
        for c in ("card4", "card6", "addr1", "addr2", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo")
        if c in merged.columns
    ]

    for row in merged.itertuples(index=False):
        row_dict = row._asdict()
        raw_tx_id = str(row_dict["TransactionID"])
        tx_id = f"ieee_cis:{raw_tx_id}"
        t_sec = int(row_dict["TransactionDT"])
        amt = float(row_dict["TransactionAmt"])
        channel = _str_or_none(row_dict.get("ProductCD")) or "UNKNOWN"
        is_fraud = int(row_dict["isFraud"])

        card_val = _str_or_none(row_dict.get("card1")) or f"anon_card_{raw_tx_id}"
        src_entity_id = f"ieee_cis:card:{card_val}"
        entity_records.append((src_entity_id, card_val, "card", t_sec, {}))

        # Destination entity priority: P_emaildomain -> merchant_or_channel fallback
        p_email = _str_or_none(row_dict.get("P_emaildomain"))
        if p_email is not None:
            dst_entity_id = f"ieee_cis:email_domain:{p_email}"
            entity_records.append((dst_entity_id, p_email, "email_domain", t_sec, {}))
            edge_type = "card_to_email"
        else:
            dst_entity_id = f"ieee_cis:merchant_or_channel:{channel}"
            entity_records.append((dst_entity_id, channel, "merchant_or_channel", t_sec, {}))
            edge_type = "card_to_product"

        edge_rows.append(
            {
                "edge_id": f"{tx_id}:{edge_type}",
                "dataset_source": "ieee_cis",
                "tx_id": tx_id,
                "src_entity_id": src_entity_id,
                "dst_entity_id": dst_entity_id,
                "edge_type": edge_type,
                "weight_amount": amt,
                "event_time_sec": t_sec,
            }
        )

        # Optional device entity link (bipartite card <-> device)
        dev_info = _str_or_none(row_dict.get("DeviceInfo"))
        dev_type = _str_or_none(row_dict.get("DeviceType"))
        device_sig = f"{dev_type or 'unknown'}:{dev_info}" if dev_info else dev_type
        if device_sig is not None:
            dev_entity_id = f"ieee_cis:device:{device_sig[:100]}"
            entity_records.append((dev_entity_id, device_sig[:128], "device", t_sec, {}))
            edge_rows.append(
                {
                    "edge_id": f"{tx_id}:card_to_device",
                    "dataset_source": "ieee_cis",
                    "tx_id": tx_id,
                    "src_entity_id": src_entity_id,
                    "dst_entity_id": dev_entity_id,
                    "edge_type": "card_to_device",
                    "weight_amount": amt,
                    "event_time_sec": t_sec,
                }
            )

        payload = _clean_json_dict({c: row_dict.get(c) for c in payload_cols})
        tx_rows.append(
            {
                "tx_id": tx_id,
                "dataset_source": "ieee_cis",
                "raw_tx_id": raw_tx_id,
                "event_time_sec": t_sec,
                "event_ts": None,  # TransactionDT is relative time, never a wall-clock timestamp
                "time_semantics": "relative_seconds",
                "amount": amt,
                "currency": "USD",
                "channel_or_type": channel,
                "src_entity_id": src_entity_id,
                "dst_entity_id": dst_entity_id,
                "device_sig": device_sig,
                "feature_payload": payload,
                "is_fraud": is_fraud,
            }
        )

    tx_df = pd.DataFrame(tx_rows)
    entities_df = _build_entities_df("ieee_cis", entity_records)
    edges_df = pd.DataFrame(edge_rows)
    return CanonicalDatasetBundle(
        dataset_source="ieee_cis",
        transactions=tx_df,
        entities=entities_df,
        graph_edges=edges_df,
        features=features_df,
    )


def ingest_ibm_aml(
    transaction_csv: str | Path,
    max_rows: int | None = None,
    chunk_size: int = 50000,
) -> CanonicalDatasetBundle:
    """Ingest IBM AML transaction log preserving bank+account composite IDs and calendar UTC timestamps."""
    tx_path = Path(transaction_csv)
    raw = _read_csv_bounded(
        tx_path,
        max_rows=max_rows,
        chunk_size=chunk_size,
        dtype={"From Bank": str, "To Bank": str, "Account": str, "Account.1": str},
    )

    missing_req = IBM_CORE_COLS - set(raw.columns)
    if missing_req:
        raise ValueError(f"IBM AML CSV missing required columns: {sorted(missing_req)}")

    raw = raw.copy()
    raw["_raw_row_idx"] = np.arange(len(raw), dtype=np.int64)
    parsed_ts = pd.to_datetime(raw["Timestamp"], utc=True, errors="raise")
    raw["_event_ts"] = parsed_ts
    raw["_event_time_sec"] = (parsed_ts.astype("int64") // 10**9).astype("int64")

    # Deterministic chronological ordering
    raw = raw.sort_values(["_event_time_sec", "_raw_row_idx"], kind="mergesort").reset_index(drop=True)

    exclude_cols = {"Timestamp", "Is Laundering", "_raw_row_idx", "_event_ts", "_event_time_sec"}
    feature_cols = [c for c in raw.columns if c not in exclude_cols]
    features_df = raw[feature_cols].copy()

    tx_rows: list[dict[str, Any]] = []
    entity_records: list[tuple[str, str, str, int, dict[str, Any]]] = []
    edge_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(raw.itertuples(index=False)):
        row_dict = row._asdict()
        # Rename Account.1 safely (itertuples mangles dots to positional/underscore)
        from_bank = str(raw.at[idx, "From Bank"]).strip()
        from_acct = str(raw.at[idx, "Account"]).strip()
        to_bank = str(raw.at[idx, "To Bank"]).strip()
        to_acct = str(raw.at[idx, "Account.1"]).strip()
        amt_paid = float(raw.at[idx, "Amount Paid"])
        pay_curr = str(raw.at[idx, "Payment Currency"]).strip()
        amt_recv = float(raw.at[idx, "Amount Received"])
        recv_curr = str(raw.at[idx, "Receiving Currency"]).strip()
        pay_fmt = str(raw.at[idx, "Payment Format"]).strip()
        is_launder = int(raw.at[idx, "Is Laundering"])
        event_ts = raw.at[idx, "_event_ts"].to_pydatetime()
        t_sec = int(raw.at[idx, "_event_time_sec"])
        raw_tx_id = str(int(raw.at[idx, "_raw_row_idx"]))
        tx_id = f"ibm_aml:{raw_tx_id}"

        src_key = f"{from_bank}:{from_acct}"
        dst_key = f"{to_bank}:{to_acct}"
        src_entity_id = f"ibm_aml:account:{src_key}"
        dst_entity_id = f"ibm_aml:account:{dst_key}"

        entity_records.append((src_entity_id, src_key, "account", t_sec, {"bank": from_bank}))
        entity_records.append((dst_entity_id, dst_key, "account", t_sec, {"bank": to_bank}))

        edge_rows.append(
            {
                "edge_id": f"{tx_id}:fund_transfer",
                "dataset_source": "ibm_aml",
                "tx_id": tx_id,
                "src_entity_id": src_entity_id,
                "dst_entity_id": dst_entity_id,
                "edge_type": f"transfer_{pay_fmt.lower().replace(' ', '_')}",
                "weight_amount": amt_paid,
                "event_time_sec": t_sec,
            }
        )

        payload = _clean_json_dict(
            {
                "from_bank": from_bank,
                "to_bank": to_bank,
                "amount_received": amt_recv,
                "receiving_currency": recv_curr,
                "payment_format": pay_fmt,
            }
        )
        tx_rows.append(
            {
                "tx_id": tx_id,
                "dataset_source": "ibm_aml",
                "raw_tx_id": raw_tx_id,
                "event_time_sec": t_sec,
                "event_ts": event_ts,
                "time_semantics": "calendar_timestamp",
                "amount": amt_paid,
                "currency": pay_curr,
                "channel_or_type": pay_fmt,
                "src_entity_id": src_entity_id,
                "dst_entity_id": dst_entity_id,
                "device_sig": None,
                "feature_payload": payload,
                "is_fraud": is_launder,
            }
        )

    tx_df = pd.DataFrame(tx_rows)
    entities_df = _build_entities_df("ibm_aml", entity_records)
    edges_df = pd.DataFrame(edge_rows)
    return CanonicalDatasetBundle(
        dataset_source="ibm_aml",
        transactions=tx_df,
        entities=entities_df,
        graph_edges=edges_df,
        features=features_df,
    )


def ingest_dataset(
    dataset_source: DatasetSource,
    transaction_csv: str | Path,
    identity_csv: str | Path | None = None,
    max_rows: int | None = None,
    chunk_size: int = 50000,
) -> CanonicalDatasetBundle:
    """Dispatch ingestion to the appropriate single-dataset loader."""
    if dataset_source == "ieee_cis":
        return ingest_ieee_cis(
            transaction_csv=transaction_csv,
            identity_csv=identity_csv,
            max_rows=max_rows,
            chunk_size=chunk_size,
        )
    if dataset_source == "ibm_aml":
        if identity_csv is not None:
            raise ValueError("IBM AML does not accept an identity_csv file.")
        return ingest_ibm_aml(
            transaction_csv=transaction_csv,
            max_rows=max_rows,
            chunk_size=chunk_size,
        )
    raise ValueError(f"Unsupported dataset_source: {dataset_source}")
