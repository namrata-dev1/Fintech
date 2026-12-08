# FinSight AI — Phase 2 Data Foundation Guide

## 1. Overview
Phase 2 establishes the canonical data foundation, reproducible ETL, leakage validation, and SQL financial analytics layer without beginning ML model training.

---

## 2. Semantic & Leakage Guarantees
1. **Temporal Semantics Preservation**:
   - **IEEE-CIS (`dataset_source = 'ieee_cis'`)**: `TransactionDT` is stored in `event_time_sec` (`BIGINT`) with `time_semantics = 'relative_seconds'` and `event_ts = NULL`, enforced by both Pydantic (`CanonicalTransaction`) and database `CHECK` constraints (`chk_time_semantics_consistency`).
   - **IBM AML (`dataset_source = 'ibm_aml'`)**: `Timestamp` is parsed as UTC `TIMESTAMPTZ` into `event_ts` and epoch seconds into `event_time_sec` with `time_semantics = 'calendar_timestamp'`, and bank+account uniqueness is preserved via composite keys (`ibm_aml:account:{bank}:{account}`).
2. **Dataset Isolation**: Every table (`entities`, `transactions`, `graph_edges`, `datasets_registry`) and SQL analytics query filters strictly by `dataset_source` so datasets are never silently mixed.
3. **Chronological & Tie-Safe Splitting**: `assign_chronological_splits()` sorts deterministically by `(event_time_sec, tx_id)` and advances split boundaries past identical timestamps so no timestamp straddles `train`/`val` or `val`/`test`, with optional `embargo_sec` purging.
4. **Fit-on-Train-Only Preprocessing**: `TabularPreprocessor` drops identifiers and target columns (`is_fraud`, `isFraud`, `Is Laundering`, `isFlaggedFraud`), fits imputers/scalers/encoders strictly on `X_train`, handles unseen categories cleanly (`-1`), and downcasts outputs to `float32`.
5. **Automated Quality & Leakage Audits**: `validate_data_quality()` and `validate_no_leakage()` verify schema constraints, single-dataset isolation, zero split ID overlap, chronological monotonicity, target isolation, train-only scaler statistics, and graph edge causality.

---

## 3. Hardware-Aware Development Workflow

### Generate Small Synthetic Samples
```bash
.venv/bin/python scripts/generate_dev_samples.py --rows 1500
```

### Run Reproducible ETL & SQL KPI Report
```bash
.venv/bin/python scripts/run_phase2_etl.py \
  --config configs/phase2_ieee_cis.yaml \
  --load-db \
  --db-url sqlite:///data/dev_finsight.db
```
For PostgreSQL, provide `--db-url postgresql+psycopg://postgres:postgres@localhost:5432/finsight_ai` (or set `FINSIGHT_DB_URL`), which executes [sql/schema_postgres.sql](file:///Users/namrata/Desktop/Fintech/sql/schema_postgres.sql).

---

## 4. Key Files
- Schema & SQL KPIs: `sql/schema_postgres.sql`, `sql/analytics_kpis.sql`
- Canonical Models & DB Layer: `src/finsight/models/canonical.py`, `src/finsight/db/tables.py`, `src/finsight/db/session.py`
- Ingestion & Samples: `src/finsight/data/ingestion.py`, `src/finsight/data/synthetic_samples.py`
- ETL & Preprocessing: `src/finsight/etl/splitter.py`, `src/finsight/etl/preprocess.py`, `src/finsight/etl/pipeline.py`
- Quality & Leakage Validation: `src/finsight/validation/quality.py`, `src/finsight/validation/leakage.py`
- SQL Analytics: `src/finsight/analytics/sql_kpis.py`
- Automated Tests: `tests/test_*.py`
