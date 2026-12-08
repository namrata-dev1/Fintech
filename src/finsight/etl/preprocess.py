"""Fit-on-train-only tabular preprocessing optimized for limited local hardware."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from finsight.models.canonical import FORBIDDEN_FEATURE_KEYS

IDENTIFIER_COLUMNS = frozenset(
    {
        "tx_id",
        "raw_tx_id",
        "TransactionID",
        "TransactionDT",
        "Timestamp",
        "event_time_sec",
        "event_ts",
        "split_name",
        "dataset_source",
    }
)


@dataclass
class PreprocessedSplits:
    """Leakage-free preprocessed feature matrices and isolated targets."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: list[str]
    numeric_cols: list[str]
    categorical_cols: list[str]


class TabularPreprocessor:
    """Stateful preprocessor that fits strictly on training features only."""

    def __init__(
        self,
        max_numeric_features: int | None = None,
        max_categorical_features: int | None = None,
        downcast_floats: bool = True,
        add_missing_indicators: bool = True,
    ) -> None:
        self.max_numeric_features = max_numeric_features
        self.max_categorical_features = max_categorical_features
        self.downcast_floats = downcast_floats
        self.add_missing_indicators = add_missing_indicators

        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.output_feature_names_: list[str] = []
        self.num_imputer_: SimpleImputer | None = None
        self.num_scaler_: StandardScaler | None = None
        self.cat_imputer_: SimpleImputer | None = None
        self.cat_encoder_: OrdinalEncoder | None = None
        self._is_fitted = False

    def _assert_no_forbidden_cols(self, df: pd.DataFrame) -> None:
        leaked = FORBIDDEN_FEATURE_KEYS.intersection(df.columns)
        if leaked:
            raise ValueError(f"Target columns cannot enter preprocessor: {sorted(leaked)}")

    def fit(self, X_train: pd.DataFrame) -> "TabularPreprocessor":
        """Fit imputers, scalers, and encoders strictly on X_train."""
        self._assert_no_forbidden_cols(X_train)
        usable = X_train.drop(columns=[c for c in IDENTIFIER_COLUMNS if c in X_train.columns], errors="ignore")

        num_cols = sorted(usable.select_dtypes(include=[np.number, "bool"]).columns.tolist())
        cat_cols = sorted([c for c in usable.columns if c not in num_cols])

        if self.max_numeric_features is not None:
            num_cols = num_cols[: self.max_numeric_features]
        if self.max_categorical_features is not None:
            cat_cols = cat_cols[: self.max_categorical_features]

        self.numeric_cols_ = num_cols
        self.categorical_cols_ = cat_cols
        out_names: list[str] = []

        if num_cols:
            num_df = usable[num_cols].astype(np.float64)
            # Drop all-NaN training columns so imputer shape stays deterministic
            valid_num = [c for c in num_cols if not num_df[c].isna().all()]
            self.numeric_cols_ = valid_num
            if valid_num:
                num_arr = num_df[valid_num].to_numpy(dtype=np.float64)
                self.num_imputer_ = SimpleImputer(
                    strategy="median", add_indicator=self.add_missing_indicators
                )
                imputed = self.num_imputer_.fit_transform(num_arr)
                self.num_scaler_ = StandardScaler()
                self.num_scaler_.fit(imputed)

                out_names.extend(valid_num)
                if self.add_missing_indicators and hasattr(self.num_imputer_, "indicator_") and self.num_imputer_.indicator_ is not None:
                    ind_idx = self.num_imputer_.indicator_.features_
                    out_names.extend([f"{valid_num[i]}__isna" for i in ind_idx])

        if cat_cols:
            cat_arr = usable[cat_cols].astype(object).where(usable[cat_cols].notna(), None).to_numpy()
            self.cat_imputer_ = SimpleImputer(strategy="constant", fill_value="__MISSING__")
            cat_imputed = self.cat_imputer_.fit_transform(cat_arr).astype(str)
            self.cat_encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-2,
                dtype=np.int32,
            )
            self.cat_encoder_.fit(cat_imputed)
            out_names.extend([f"{c}__ord" for c in cat_cols])

        self.output_feature_names_ = out_names
        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform a feature DataFrame using train-fitted statistics only."""
        if not self._is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted before transform().")
        self._assert_no_forbidden_cols(X)

        blocks: list[np.ndarray] = []
        float_dtype = np.float32 if self.downcast_floats else np.float64

        if self.numeric_cols_ and self.num_imputer_ is not None and self.num_scaler_ is not None:
            num_arr = X[self.numeric_cols_].to_numpy(dtype=np.float64)
            num_imp = self.num_imputer_.transform(num_arr)
            num_scaled = self.num_scaler_.transform(num_imp).astype(float_dtype)
            blocks.append(num_scaled)

        if self.categorical_cols_ and self.cat_imputer_ is not None and self.cat_encoder_ is not None:
            cat_arr = X[self.categorical_cols_].astype(object).where(X[self.categorical_cols_].notna(), None).to_numpy()
            cat_imp = self.cat_imputer_.transform(cat_arr).astype(str)
            cat_enc = self.cat_encoder_.transform(cat_imp).astype(float_dtype)
            blocks.append(cat_enc)

        if not blocks:
            return pd.DataFrame(index=X.index)

        mat = np.hstack(blocks)
        return pd.DataFrame(mat, columns=self.output_feature_names_, index=X.index)

    def fit_transform_splits(
        self,
        features_df: pd.DataFrame,
        transactions_df: pd.DataFrame,
    ) -> PreprocessedSplits:
        """Fit strictly on train rows, then transform train, val, and test splits."""
        train_mask = transactions_df["split_name"] == "train"
        val_mask = transactions_df["split_name"] == "val"
        test_mask = transactions_df["split_name"] == "test"

        X_train_raw = features_df.loc[train_mask].reset_index(drop=True)
        X_val_raw = features_df.loc[val_mask].reset_index(drop=True)
        X_test_raw = features_df.loc[test_mask].reset_index(drop=True)

        self.fit(X_train_raw)

        return PreprocessedSplits(
            X_train=self.transform(X_train_raw),
            y_train=transactions_df.loc[train_mask, "is_fraud"].astype(np.int8).reset_index(drop=True),
            X_val=self.transform(X_val_raw),
            y_val=transactions_df.loc[val_mask, "is_fraud"].astype(np.int8).reset_index(drop=True),
            X_test=self.transform(X_test_raw),
            y_test=transactions_df.loc[test_mask, "is_fraud"].astype(np.int8).reset_index(drop=True),
            feature_names=list(self.output_feature_names_),
            numeric_cols=list(self.numeric_cols_),
            categorical_cols=list(self.categorical_cols_),
        )
