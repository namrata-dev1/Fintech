"""Shared pytest fixtures for Phase 2 tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine

from finsight.data.synthetic_samples import generate_ibm_aml_sample, generate_ieee_cis_sample
from finsight.db.session import create_db_engine, init_schema


@pytest.fixture(scope="session")
def ieee_sample_paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    out = tmp_path_factory.mktemp("ieee_sample")
    return generate_ieee_cis_sample(out, n_rows=300, seed=42)


@pytest.fixture(scope="session")
def ibm_sample_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("ibm_sample")
    return generate_ibm_aml_sample(out, n_rows=300, seed=42)


@pytest.fixture()
def sqlite_engine(tmp_path: Path) -> Engine:
    db_file = tmp_path / "test_finsight.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    init_schema(engine)
    return engine
