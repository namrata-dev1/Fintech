"""CLI entrypoint to execute Phase 2 ETL, leakage validation, DB load, and SQL KPIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finsight.analytics.sql_kpis import generate_analytics_report
from finsight.config import load_phase2_config
from finsight.db.session import create_db_engine
from finsight.etl.pipeline import run_phase2_etl


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinSight AI Phase 2 ETL and SQL KPI report.")
    parser.add_argument("--config", type=Path, required=True, help="Path to Phase 2 YAML config.")
    parser.add_argument("--load-db", action="store_true", help="Load canonical tables into configured db_url.")
    parser.add_argument("--db-url", type=str, default=None, help="Override db_url (e.g. sqlite:///data/dev.db).")
    parser.add_argument("--schema-sql", type=Path, default=Path("sql/schema_postgres.sql"))
    args = parser.parse_args()

    cfg = load_phase2_config(args.config)
    if args.db_url:
        cfg.db_url = args.db_url

    result, _ = run_phase2_etl(
        cfg,
        persist_artifacts=True,
        load_db=args.load_db,
        schema_sql_path=args.schema_sql,
    )

    summary = {
        "run_id": result.run_id,
        "dataset_source": result.dataset_source,
        "split_summary": result.split_summary.__dict__,
        "quality_passed": result.quality_report.passed,
        "leakage_passed": result.leakage_report.passed,
        "leakage_checks": result.leakage_report.checks,
        "db_counts": result.db_counts,
    }

    if args.load_db and cfg.db_url:
        engine = create_db_engine(cfg.db_url)
        summary["sql_analytics_report"] = generate_analytics_report(engine, cfg.dataset_source)

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
