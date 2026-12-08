"""Canonical Pydantic data models preserving dataset-specific semantics."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

DatasetSource = Literal["ieee_cis", "ibm_aml"]
TimeSemantics = Literal["relative_seconds", "calendar_timestamp"]
SplitName = Literal["train", "val", "test"]
EntityType = Literal[
    "card",
    "account",
    "email_domain",
    "device",
    "address",
    "merchant_or_channel",
]

FORBIDDEN_FEATURE_KEYS = frozenset({"is_fraud", "isFraud", "Is Laundering", "isFlaggedFraud"})


class CanonicalEntity(BaseModel):
    """Normalized entity node scoped strictly to a single dataset_source."""

    entity_id: str = Field(min_length=1, max_length=192)
    dataset_source: DatasetSource
    entity_key: str = Field(min_length=1, max_length=128)
    entity_type: EntityType
    first_seen_time_sec: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CanonicalTransaction(BaseModel):
    """Normalized transaction record with explicit temporal semantics."""

    tx_id: str = Field(min_length=1, max_length=128)
    dataset_source: DatasetSource
    raw_tx_id: str = Field(min_length=1, max_length=128)
    event_time_sec: int = Field(ge=0)
    event_ts: datetime | None = None
    time_semantics: TimeSemantics
    amount: Decimal = Field(ge=Decimal("0"))
    currency: str = Field(min_length=1, max_length=16)
    channel_or_type: str = Field(min_length=1, max_length=64)
    src_entity_id: str = Field(min_length=1, max_length=192)
    dst_entity_id: str | None = Field(default=None, max_length=192)
    device_sig: str | None = Field(default=None, max_length=256)
    split_name: SplitName
    feature_payload: dict[str, Any] = Field(default_factory=dict)
    is_fraud: Literal[0, 1]

    @model_validator(mode="after")
    def validate_semantics(self) -> "CanonicalTransaction":
        if self.dataset_source == "ieee_cis":
            if self.time_semantics != "relative_seconds":
                raise ValueError("IEEE-CIS must use time_semantics='relative_seconds'.")
            if self.event_ts is not None:
                raise ValueError(
                    "IEEE-CIS TransactionDT is relative time, not a calendar timestamp; event_ts must be None."
                )
        elif self.dataset_source == "ibm_aml":
            if self.time_semantics != "calendar_timestamp":
                raise ValueError("IBM AML must use time_semantics='calendar_timestamp'.")
            if self.event_ts is None:
                raise ValueError("IBM AML requires a valid calendar event_ts.")

        leaked_keys = FORBIDDEN_FEATURE_KEYS.intersection(self.feature_payload.keys())
        if leaked_keys:
            raise ValueError(f"Target leakage detected in feature_payload: {sorted(leaked_keys)}")
        return self


class CanonicalGraphEdge(BaseModel):
    """Directed or entity-link edge emitted strictly at the transaction's event_time_sec."""

    edge_id: str = Field(min_length=1, max_length=192)
    dataset_source: DatasetSource
    tx_id: str = Field(min_length=1, max_length=128)
    src_entity_id: str = Field(min_length=1, max_length=192)
    dst_entity_id: str = Field(min_length=1, max_length=192)
    edge_type: str = Field(min_length=1, max_length=48)
    weight_amount: Decimal = Field(ge=Decimal("0"))
    event_time_sec: int = Field(ge=0)
    split_name: SplitName
