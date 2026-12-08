"""Unsupervised anomaly detection baselines and calibrated hybrid fusion (E3 & E5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor

AnomalyMethod = Literal["isolation_forest", "lof", "pca_recon"]


class UnsupervisedAnomalyDetector:
    """Trains purely on X_train features (zero labels) and outputs [0, 1]-scaled anomaly scores."""

    def __init__(
        self,
        method: AnomalyMethod = "isolation_forest",
        random_state: int = 42,
        n_estimators: int = 200,
        n_neighbors: int = 20,
        pca_components: int = 10,
    ) -> None:
        self.method = method
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.n_neighbors = n_neighbors
        self.pca_components = pca_components

        self.model_: Any = None
        self.train_min_: float = 0.0
        self.train_max_: float = 1.0
        self._is_fitted = False

    def _raw_anomaly_score(self, X: pd.DataFrame) -> np.ndarray:
        arr = X.to_numpy(dtype=np.float64)
        if self.method in {"isolation_forest", "lof"}:
            # Higher score = more anomalous
            return -self.model_.decision_function(arr)
        if self.method == "pca_recon":
            proj = self.model_.transform(arr)
            recon = self.model_.inverse_transform(proj)
            return np.mean((arr - recon) ** 2, axis=1)
        raise ValueError(f"Unsupported anomaly method: {self.method}")

    def fit(self, X_train: pd.DataFrame) -> "UnsupervisedAnomalyDetector":
        """Fit anomaly detector strictly on unlabeled X_train."""
        arr = X_train.to_numpy(dtype=np.float64)
        if self.method == "isolation_forest":
            self.model_ = IsolationForest(
                n_estimators=self.n_estimators,
                contamination="auto",
                max_samples="auto",
                random_state=self.random_state,
                n_jobs=2,
            )
            self.model_.fit(arr)
        elif self.method == "lof":
            k = max(2, min(self.n_neighbors, len(arr) - 1))
            self.model_ = LocalOutlierFactor(n_neighbors=k, novelty=True, contamination="auto")
            self.model_.fit(arr)
        elif self.method == "pca_recon":
            n_comp = max(1, min(self.pca_components, arr.shape[1], len(arr)))
            self.model_ = PCA(n_components=n_comp, random_state=self.random_state)
            self.model_.fit(arr)
        else:
            raise ValueError(f"Unsupported anomaly method: {self.method}")

        raw_train = self._raw_anomaly_score(X_train)
        self.train_min_ = float(np.percentile(raw_train, 1.0))
        self.train_max_ = float(np.percentile(raw_train, 99.0))
        if self.train_max_ <= self.train_min_:
            self.train_max_ = self.train_min_ + 1.0
        self._is_fitted = True
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Return train-normalized anomaly scores clipped to [0, 1]."""
        if not self._is_fitted:
            raise RuntimeError("UnsupervisedAnomalyDetector must be fitted before score().")
        raw = self._raw_anomaly_score(X)
        scaled = (raw - self.train_min_) / (self.train_max_ - self.train_min_)
        return np.clip(scaled, 0.0, 1.0)


@dataclass
class HybridScoreFusion:
    """E5 calibrated hybrid fusion combining supervised E4 probability and E3a anomaly score."""

    random_state: int = 42
    meta_model: LogisticRegression | None = None

    def fit(
        self,
        val_sup_prob: np.ndarray,
        val_anom_score: np.ndarray,
        y_val: np.ndarray,
    ) -> "HybridScoreFusion":
        """Fit fusion meta-learner strictly on the validation split."""
        X_meta = np.column_stack([val_sup_prob, val_anom_score])
        y_v = np.asarray(y_val, dtype=np.int32)
        if len(np.unique(y_v)) < 2:
            self.meta_model = None
            return self
        # Keep class_weight=None so calibrated base-rate probabilities are preserved
        lr = LogisticRegression(C=1.0, max_iter=500, random_state=self.random_state)
        lr.fit(X_meta, y_v)
        self.meta_model = lr
        return self

    def predict_proba(
        self,
        sup_prob: np.ndarray,
        anom_score: np.ndarray,
    ) -> np.ndarray:
        if self.meta_model is None:
            return np.clip(0.85 * sup_prob + 0.15 * anom_score, 0.0, 1.0)
        X_meta = np.column_stack([sup_prob, anom_score])
        return np.clip(self.meta_model.predict_proba(X_meta)[:, 1], 0.0, 1.0)
