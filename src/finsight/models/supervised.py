"""Supervised fraud classification models, validation calibration, and threshold tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from xgboost import XGBClassifier

SupervisedModelName = Literal["logreg", "random_forest", "xgboost"]
CalibrationMethod = Literal["none", "isotonic", "platt"]


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    """Compute negative/positive ratio for imbalanced binary classification."""
    y_arr = np.asarray(y_train, dtype=np.int32)
    pos = int((y_arr == 1).sum())
    neg = int((y_arr == 0).sum())
    if pos == 0:
        return 1.0
    return max(1.0, neg / pos)


def build_supervised_model(
    model_name: SupervisedModelName,
    y_train: np.ndarray,
    random_state: int = 42,
    params: dict[str, Any] | None = None,
) -> Any:
    """Instantiate a supervised classifier configured for severe class imbalance."""
    extra = params or {}
    if model_name == "logreg":
        defaults = {
            "max_iter": 1000,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "C": 1.0,
            "random_state": random_state,
        }
        defaults.update(extra)
        return LogisticRegression(**defaults)

    if model_name == "random_forest":
        defaults = {
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 4,
            "class_weight": "balanced_subsample",
            "n_jobs": 2,
            "random_state": random_state,
        }
        defaults.update(extra)
        return RandomForestClassifier(**defaults)

    if model_name == "xgboost":
        spw = compute_scale_pos_weight(y_train)
        defaults = {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 3,
            "scale_pos_weight": spw,
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "n_jobs": 2,
            "random_state": random_state,
        }
        defaults.update(extra)
        return XGBClassifier(**defaults)

    raise ValueError(f"Unsupported supervised model_name: {model_name}")


def fit_supervised_model(
    model_name: SupervisedModelName,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    random_state: int = 42,
    params: dict[str, Any] | None = None,
) -> Any:
    """Fit supervised classifier strictly on training data."""
    clf = build_supervised_model(model_name, y_train=y_train, random_state=random_state, params=params)
    clf.fit(X_train, y_train)
    return clf


@dataclass
class ValidationCalibrator:
    """Probability calibrator fit strictly on the validation split."""

    method: CalibrationMethod
    calibrator: Any | None = None

    def fit(self, raw_val_scores: np.ndarray, y_val: np.ndarray) -> "ValidationCalibrator":
        scores = np.asarray(raw_val_scores, dtype=np.float64)
        y_v = np.asarray(y_val, dtype=np.int32)
        if self.method == "none" or len(np.unique(y_v)) < 2:
            self.calibrator = None
            return self
        if self.method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(scores, y_v)
            self.calibrator = iso
            return self
        if self.method == "platt":
            lr = LogisticRegression(solver="lbfgs", max_iter=500)
            lr.fit(scores.reshape(-1, 1), y_v)
            self.calibrator = lr
            return self
        raise ValueError(f"Unsupported calibration method: {self.method}")

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(raw_scores, dtype=np.float64)
        if self.calibrator is None:
            return np.clip(scores, 0.0, 1.0)
        if self.method == "isotonic":
            return np.clip(self.calibrator.predict(scores), 0.0, 1.0)
        if self.method == "platt":
            return np.clip(self.calibrator.predict_proba(scores.reshape(-1, 1))[:, 1], 0.0, 1.0)
        return np.clip(scores, 0.0, 1.0)


def select_validation_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    beta: float = 2.0,
) -> float:
    """Select optimal operating threshold on validation split maximizing F-beta."""
    y_v = np.asarray(y_val, dtype=np.int32)
    probs = np.asarray(val_probs, dtype=np.float64)
    if len(np.unique(y_v)) < 2:
        return 0.5

    quantiles = np.linspace(0.05, 0.95, 37)
    candidates = np.unique(np.concatenate([quantiles, np.quantile(probs, quantiles)]))
    best_thresh = 0.5
    best_score = -1.0
    for th in candidates:
        preds = (probs >= th).astype(np.int32)
        if preds.sum() == 0:
            continue
        score = float(fbeta_score(y_v, preds, beta=beta, zero_division=0))
        if score > best_score:
            best_score = score
            best_thresh = float(th)
    return best_thresh
