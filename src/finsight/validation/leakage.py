"""Strict temporal, entity, target, and preprocessing leakage validators."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from finsight.etl.preprocess import PreprocessedSplits, TabularPreprocessor
from finsight.models.canonical import FORBIDDEN_FEATURE_KEYS


@dataclass
class LeakageReport:
    """Results of automated data leakage assertions."""

    checks: dict[str, bool]
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0 and all(self.checks.values())


def validate_no_leakage(
    transactions_df: pd.DataFrame,
    edges_df: pd.DataFrame | None = None,
    preprocessed: PreprocessedSplits | None = None,
    preprocessor: TabularPreprocessor | None = None,
    embargo_sec: int = 0,
    allow_mixed_datasets: bool = False,
    raise_on_error: bool = True,
) -> LeakageReport:
    """Run all temporal, target, dataset-isolation, preprocessing, and graph causality checks."""
    checks: dict[str, bool] = {}
    errors: list[str] = []

    # 1. Dataset isolation check
    n_sources = int(transactions_df["dataset_source"].nunique())
    iso_ok = allow_mixed_datasets or (n_sources == 1)
    checks["single_dataset_isolation"] = iso_ok
    if not iso_ok:
        errors.append(
            f"Mixed dataset_source detected ({transactions_df['dataset_source'].unique().tolist()}) without explicit justification."
        )

    # 2. Required split coverage & zero ID overlap
    required_splits = {"train", "val", "test"}
    present_splits = set(transactions_df["split_name"].unique())
    splits_present_ok = required_splits.issubset(present_splits)
    checks["all_splits_present"] = splits_present_ok
    if not splits_present_ok:
        errors.append(f"Missing splits: {sorted(required_splits - present_splits)}")

    train_df = transactions_df[transactions_df["split_name"] == "train"]
    val_df = transactions_df[transactions_df["split_name"] == "val"]
    test_df = transactions_df[transactions_df["split_name"] == "test"]

    train_ids = set(train_df["tx_id"])
    val_ids = set(val_df["tx_id"])
    test_ids = set(test_df["tx_id"])
    overlap_ok = not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
    checks["zero_split_id_overlap"] = overlap_ok
    if not overlap_ok:
        errors.append("Transaction ID overlap detected across train/val/test splits.")

    # 3. Strict chronological boundaries & zero boundary timestamp tie-straddling
    chrono_ok = False
    if splits_present_ok and not train_df.empty and not val_df.empty and not test_df.empty:
        tr_max = int(train_df["event_time_sec"].max())
        va_min = int(val_df["event_time_sec"].min())
        va_max = int(val_df["event_time_sec"].max())
        te_min = int(test_df["event_time_sec"].min())

        tv_ok = (tr_max < va_min) and ((va_min - tr_max) > embargo_sec if embargo_sec > 0 else True)
        vt_ok = (va_max < te_min) and ((te_min - va_max) > embargo_sec if embargo_sec > 0 else True)
        chrono_ok = tv_ok and vt_ok
        if not tv_ok:
            errors.append(
                f"Chronological/embargo violation train->val: train_max={tr_max}, val_min={va_min}, embargo={embargo_sec}"
            )
        if not vt_ok:
            errors.append(
                f"Chronological/embargo violation val->test: val_max={va_max}, test_min={te_min}, embargo={embargo_sec}"
            )
    checks["strict_chronological_order"] = chrono_ok

    # 4. Target isolation in feature_payload and preprocessed feature names
    payload_leaks = 0
    if "feature_payload" in transactions_df.columns:
        for payload in transactions_df["feature_payload"]:
            if isinstance(payload, dict) and FORBIDDEN_FEATURE_KEYS.intersection(payload.keys()):
                payload_leaks += 1
    feat_leaks: set[str] = set()
    if preprocessed is not None:
        feat_leaks = FORBIDDEN_FEATURE_KEYS.intersection(set(preprocessed.feature_names))
    target_iso_ok = (payload_leaks == 0) and (len(feat_leaks) == 0)
    checks["target_isolated_from_features"] = target_iso_ok
    if not target_iso_ok:
        errors.append(
            f"Target leakage detected: payload_leaks={payload_leaks}, feature_leaks={sorted(feat_leaks)}"
        )

    # 5. Preprocessed matrix integrity & train-only scaler fit verification
    if preprocessed is not None:
        shapes_ok = (
            len(preprocessed.X_train) == len(train_df)
            and len(preprocessed.X_val) == len(val_df)
            and len(preprocessed.X_test) == len(test_df)
            and list(preprocessed.X_train.columns) == list(preprocessed.X_val.columns) == list(preprocessed.X_test.columns)
        )
        checks["preprocessed_alignment"] = shapes_ok
        if not shapes_ok:
            errors.append("Preprocessed split shapes or column order misaligned with split transactions.")

        finite_ok = (
            np.isfinite(preprocessed.X_train.to_numpy(dtype=np.float64)).all()
            and np.isfinite(preprocessed.X_val.to_numpy(dtype=np.float64)).all()
            and np.isfinite(preprocessed.X_test.to_numpy(dtype=np.float64)).all()
        )
        checks["preprocessed_finite_values"] = bool(finite_ok)
        if not finite_ok:
            errors.append("Non-finite (NaN/Inf) values found in preprocessed feature matrices.")

        if preprocessor is not None and preprocessor.num_scaler_ is not None and preprocessor.numeric_cols_:
            seen = int(np.asarray(preprocessor.num_scaler_.n_samples_seen_).ravel()[0])
            fit_count_ok = seen == len(train_df)
            # StandardScaler fit strictly on X_train yields near-zero sample mean on X_train numeric columns
            train_num_means = preprocessed.X_train[preprocessor.numeric_cols_].mean().abs().max()
            fit_mean_ok = bool(train_num_means < 1e-3)
            checks["train_only_scaler_fit"] = bool(fit_count_ok and fit_mean_ok)
            if not (fit_count_ok and fit_mean_ok):
                errors.append(
                    f"Preprocessor scaler mismatch: n_samples_seen={seen} vs train_rows={len(train_df)}, max_train_mean={train_num_means:.6f}"
                )

    # 6. Graph edge temporal causality check
    if edges_df is not None and not edges_df.empty and chrono_ok:
        tx_time_map = transactions_df.set_index("tx_id")["event_time_sec"]
        tx_split_map = transactions_df.set_index("tx_id")["split_name"]
        mapped_t = edges_df["tx_id"].map(tx_time_map)
        mapped_s = edges_df["tx_id"].map(tx_split_map)

        edge_match_ok = bool(
            (edges_df["event_time_sec"] == mapped_t).all()
            and (edges_df["split_name"] == mapped_s).all()
        )
        va_min = int(val_df["event_time_sec"].min())
        te_min = int(test_df["event_time_sec"].min())
        train_edges_ok = bool((edges_df.loc[edges_df["split_name"] == "train", "event_time_sec"] < va_min).all())
        val_edges_ok = bool((edges_df.loc[edges_df["split_name"] == "val", "event_time_sec"] < te_min).all())
        graph_ok = edge_match_ok and train_edges_ok and val_edges_ok
        checks["graph_edge_causality"] = graph_ok
        if not graph_ok:
            errors.append("Graph edge timestamp or split causality violation detected.")

    report = LeakageReport(checks=checks, errors=errors)
    if raise_on_error and not report.passed:
        raise AssertionError("Leakage check failed:\n- " + "\n- ".join(report.errors))
    return report
