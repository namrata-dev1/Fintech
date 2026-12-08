"""CLI entrypoint to execute Phase 3 experiments E1-E6 on a single isolated dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finsight.config import load_phase3_config
from finsight.experiments.runner import run_phase3_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinSight AI Phase 3 experiments (E1-E6).")
    parser.add_argument("--config", type=Path, required=True, help="Path to Phase 3 YAML config.")
    parser.add_argument("--load-db", action="store_true", help="Persist E4/E5 predictions and SHAP to DB.")
    parser.add_argument("--db-url", type=str, default=None, help="Override db_url.")
    parser.add_argument("--schema-sql", type=Path, default=Path("sql/schema_postgres.sql"))
    args = parser.parse_args()

    cfg = load_phase3_config(args.config)
    if args.db_url:
        cfg.db_url = args.db_url

    res = run_phase3_experiments(
        cfg,
        persist_artifacts=True,
        load_db=args.load_db,
        schema_sql_path=args.schema_sql,
    )
    print(json.dumps(res.metrics_summary, indent=2))


if __name__ == "__main__":
    main()
