"""Tests for fit-on-train-only TabularPreprocessor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finsight.etl.preprocess import TabularPreprocessor


def test_preprocessor_fits_strictly_on_train_only() -> None:
    X_train = pd.DataFrame(
        {
            "amt": [10.0, 20.0, 30.0, np.nan],
            "cat": ["A", "B", "A", None],
        }
    )
    # Extreme outliers & unseen category in val/test MUST NOT alter fitted train parameters
    X_val = pd.DataFrame(
        {
            "amt": [1_000_000.0, 2_000_000.0],
            "cat": ["UNSEEN_CAT", "A"],
        }
    )

    prep_alone = TabularPreprocessor(downcast_floats=True, add_missing_indicators=True).fit(X_train)
    val_out = prep_alone.transform(X_val)

    # Train median of [10, 20, 30] is 20.0; imputed train = [10, 20, 30, 20], mean=20.0
    assert prep_alone.num_imputer_ is not None
    assert prep_alone.num_scaler_ is not None
    assert prep_alone.num_imputer_.statistics_[0] == pytest.approx(20.0)
    assert prep_alone.num_scaler_.mean_[0] == pytest.approx(20.0)
    assert int(np.asarray(prep_alone.num_scaler_.n_samples_seen_).ravel()[0]) == 4

    # Unknown category maps cleanly to -1 without error
    assert float(val_out.loc[0, "cat__ord"]) == -1.0
    assert val_out["amt"].dtype == np.float32


def test_preprocessor_rejects_target_columns() -> None:
    df = pd.DataFrame({"amt": [10.0, 20.0], "isFraud": [0, 1]})
    prep = TabularPreprocessor()
    with pytest.raises(ValueError, match="Target columns"):
        prep.fit(df)
