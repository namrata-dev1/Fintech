"""Reproducible Phase 2 ETL pipeline orchestrator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from finsight.config import Phase2Config
from finsight.data.ingestion import ingest_dataset
from finsight.db.session import create_db_engine, init_schema, load_canonical_to_db
from finsight.etl.preprocess import PreprocessedSplits, TabularPreprocessor
from finsight.etl.splitter import SplitSummary, assign_chronological_splits
from finsight.validation.leakage import LeakageReport, validate_no_leakage
from finsight.validation.quality import QualityReport, validate_data_quality


@dataclass
class Phase2RunResult:
    """Outputs and audit reports produced by a Phase 2 ETL run."""

    run_id: str
    dataset_source: str
    split_summary: SplitSummary
    quality_report: QualityReport
    leakage_report: LeakageReport
    output_dir: Path
    db_counts: dict[str, int] | None = None


def run_phase2_etl(
    config: Phase2Config,
    persist_artifacts: bool = True,
    load_db: bool = False,
    schema_sql_path: Path | None = None,
) -> tuple[Phase2RunResult, PreprocessedSplits]:
    """Execute ingestion -> chronological split -> fit-on-train preprocess -> quality & leakage audits."""
    bundle = ingest_dataset(
        dataset_source=config.dataset_source,
        transaction_csv=config.transaction_csv,
        identity_csv=config.identity_csv,
        max_rows=config.max_rows,
        chunk_size=config.chunk_size,
    )

    tx_split, edges_split, feat_split, split_summary = assign_chronological_splits(
        transactions_df=bundle.transactions,
        edges_df=bundle.graph_edges,
        features_df=bundle.features,
        train_ratio=config.split.train_ratio,
        val_ratio=config.split.val_ratio,
        test_ratio=config.split.test_ratio,
        embargo_sec=config.split.embargo_sec,
    )

    preprocessor = TabularPreprocessor(
        max_numeric_features=config.preprocess.max_numeric_features,
        max_categorical_features=config.preprocess.max_categorical_features,
        downcast_floats=config.preprocess.downcast_floats,
        add_missing_indicators=config.preprocess.add_missing_indicators,
    )
    preprocessed = preprocessor.fit_transform_splits(feat_split, tx_split)

    quality_report = validate_data_quality(
        transactions_df=tx_split,
        entities_df=bundle.entities,
        edges_df=edges_split,
        features_df=feat_split,
        raise_on_error=True,
    )
    leakage_report = validate_no_leakage(
        transactions_df=tx_split,
        edges_df=edges_split,
        preprocessed=preprocessed,
        preprocessor=preprocessor,
        embargo_sec=config.split.embargo_sec,
        allow_mixed_datasets=False,
        raise_on_error=True,
    )

    cfg_hash = config.config_hash()
    run_id = f"{config.dataset_source}_{cfg_hash}"
    dataset_out = config.output_dir / config.dataset_source

    if persist_artifacts:
        dataset_out.mkdir(parents=True, exist_ok=True)
        preprocessed.X_train.assign(is_fraud=preprocessed.y_train.to_numpy()).to_parquet(
            dataset_out / "train.parquet", index=False
        )
        preprocessed.X_val.assign(is_fraud=preprocessed.y_val.to_numpy()).to_parquet(
            dataset_out / "val.parquet", index=False
        )
        preprocessed.X_test.assign(is_fraud=preprocessed.y_test.to_numpy()).to_parquet(
            dataset_out / "test.parquet", index=False
        )
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "dataset_source": config.dataset_source,
            "config_hash": cfg_hash,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "split_summary": asdict(split_summary),
            "feature_count": len(preprocessed.feature_names),
            "feature_names": preprocessed.feature_names,
            "quality_passed": quality_report.passed,
            "fraud_rate_by_split": quality_report.fraud_rate_by_split,
            "leakage_checks": leakage_report.checks,
            "leakage_passed": leakage_report.passed,
        }
        (dataset_out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    db_counts: dict[str, int] | None = None
    if load_db:
        if not config.db_url:
            raise ValueError("load_db=True requires db_url in config or FINSIGHT_DB_URL env var.")
        engine = create_db_engine(config.db_url)
        init_schema(engine, schema_sql_path=schema_sql_path)
        registry_rec = {
            "run_id": f"{run_id}_{int(datetime.now(timezone.utc).timestamp())}",
            "dataset_source": config.dataset_source,
            "config_hash": cfg_hash,
            "total_rows": split_summary.kept_rows,
            "train_rows": split_summary.train_rows,
            "val_rows": split_summary.val_rows,
            "test_rows": split_summary.test_rows,
            "train_max_time_sec": split_summary.train_max_time_sec,
            "val_min_time_sec": split_summary.val_min_time_sec,
            "val_max_time_sec": split_summary.val_max_time_sec,
            "test_min_time_sec": split_summary.test_min_time_sec,
            "leakage_verified": leakage_report.passed,
        }
        db_counts = load_canonical_to_db(
            engine=engine,
            entities_df=bundle.entities,
            transactions_df=tx_split,
            edges_df=edges_split,
            registry_record=registry_rec,
            replace_dataset_source=config.dataset_source,
        )

    return (
        Phase2RunResult(
            run_id=run_id,
            dataset_source=config.dataset_source,
            split_summary=split_summary,
            quality_report=quality_report,
            leakage_report=leakage_report,
            output_dir=dataset_out,
            db_counts=db_counts,
        ),
        preprocessed,
    )
