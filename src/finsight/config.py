"""Configuration models and YAML/environment loaders for FinSight AI."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class SplitConfig(BaseModel):
    """Chronological dataset split configuration."""

    train_ratio: float = Field(default=0.60, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.20, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.20, gt=0.0, lt=1.0)
    embargo_sec: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_ratios(self) -> "SplitConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class PreprocessConfig(BaseModel):
    """Fit-on-train-only preprocessing configuration."""

    max_numeric_features: int | None = Field(default=None, ge=1)
    max_categorical_features: int | None = Field(default=None, ge=1)
    downcast_floats: bool = True
    add_missing_indicators: bool = True


class Phase2Config(BaseModel):
    """Top-level Phase 2 ETL and validation configuration."""

    dataset_source: Literal["ieee_cis", "ibm_aml"]
    transaction_csv: Path
    identity_csv: Path | None = None
    output_dir: Path = Path("data/processed")
    max_rows: int | None = Field(default=None, ge=10)
    chunk_size: int = Field(default=50000, ge=100)
    db_url: str | None = None
    random_seed: int = 42
    split: SplitConfig = Field(default_factory=SplitConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)

    @model_validator(mode="after")
    def validate_dataset_paths(self) -> "Phase2Config":
        if self.dataset_source == "ibm_aml" and self.identity_csv is not None:
            raise ValueError("IBM AML does not use an identity_csv file.")
        return self

    def config_hash(self) -> str:
        """Return a deterministic SHA-256 hash of config parameters."""
        payload = self.model_dump(mode="json")
        raw = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_phase2_config(path: str | Path) -> Phase2Config:
    """Load and validate a Phase 2 YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not data.get("db_url"):
        env_db = os.getenv("FINSIGHT_DB_URL")
        if env_db:
            data["db_url"] = env_db
    return Phase2Config(**data)


class GraphConfig(BaseModel):
    """Causal trailing-window [t - W, t) NetworkX graph configuration."""

    window_sec: int = Field(default=7 * 86400, gt=0)
    pagerank_refresh_batches: int = Field(default=25, ge=1)


class Phase3Config(BaseModel):
    """Top-level Phase 3 experiment configuration for a single isolated dataset."""

    dataset_source: Literal["ieee_cis", "ibm_aml"]
    transaction_csv: Path
    identity_csv: Path | None = None
    artifacts_dir: Path = Path("artifacts/phase3")
    max_rows: int | None = Field(default=None, ge=20)
    chunk_size: int = Field(default=50000, ge=100)
    db_url: str | None = None
    random_seed: int = 42
    calibration_method: Literal["none", "isotonic", "platt"] = "isotonic"
    shap_sample_size: int = Field(default=100, ge=10)
    bootstrap_resamples: int = Field(default=200, ge=50)
    e1_high_amount_threshold: float = Field(default=250.0, gt=0.0)
    e1_velocity_threshold: int = Field(default=3, ge=1)
    run_leakage_diagnostic: bool = False
    split: SplitConfig = Field(default_factory=SplitConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)

    @model_validator(mode="after")
    def validate_dataset_paths(self) -> "Phase3Config":
        if self.dataset_source == "ibm_aml" and self.identity_csv is not None:
            raise ValueError("IBM AML does not use an identity_csv file.")
        return self

    def config_hash(self) -> str:
        """Return a deterministic SHA-256 hash of Phase 3 parameters."""
        payload = self.model_dump(mode="json")
        raw = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_phase3_config(path: str | Path) -> Phase3Config:
    """Load and validate a Phase 3 YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not data.get("db_url"):
        env_db = os.getenv("FINSIGHT_DB_URL")
        if env_db:
            data["db_url"] = env_db
    return Phase3Config(**data)
