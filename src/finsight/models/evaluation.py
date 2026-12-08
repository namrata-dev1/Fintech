"""Imbalanced classification, calibration, threshold, and financial cost evaluation metrics."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    roc_auc_score,
    roc_curve,
)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        count = int(mask.sum())
        if count > 0:
            acc = float(y_t[mask].mean())
            conf = float(y_p[mask].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def recall_at_fixed_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_fpr: float,
) -> float:
    """Compute maximum achievable recall subject to FPR <= max_fpr."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_t)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_t, y_s)
    valid = fpr <= max_fpr
    return float(np.max(tpr[valid])) if np.any(valid) else 0.0


def precision_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int,
) -> tuple[float, int]:
    """Compute precision within top-k highest-scoring alerts (bounded by sample size)."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_s = np.asarray(y_score, dtype=np.float64)
    n = len(y_t)
    if n == 0 or k <= 0:
        return 0.0, 0
    eff_k = min(k, n)
    top_idx = np.argsort(-y_s, kind="mergesort")[:eff_k]
    return float(y_t[top_idx].mean()), eff_k


def compute_financial_cost_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    amounts: np.ndarray | None = None,
    fp_investigation_cost: float = 15.0,
) -> dict[str, float]:
    """Compute expected cost matrix (FP investigation cost vs FN missed fraud loss)."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_pred, dtype=np.int32)
    fp_count = int(((y_p == 1) & (y_t == 0)).sum())
    fn_mask = (y_p == 0) & (y_t == 1)
    tp_mask = (y_p == 1) & (y_t == 1)

    if amounts is not None:
        amt = np.asarray(amounts, dtype=np.float64)
        fn_loss = float(amt[fn_mask].sum())
        tp_prevented = float(amt[tp_mask].sum())
        baseline_fraud_loss = float(amt[y_t == 1].sum())
    else:
        fn_loss = float(fn_mask.sum() * 100.0)
        tp_prevented = float(tp_mask.sum() * 100.0)
        baseline_fraud_loss = float((y_t == 1).sum() * 100.0)

    fp_cost = fp_count * fp_investigation_cost
    total_cost = fp_cost + fn_loss
    net_savings = baseline_fraud_loss - total_cost
    return {
        "fp_investigation_cost": round(fp_cost, 2),
        "fn_missed_fraud_loss": round(fn_loss, 2),
        "tp_prevented_fraud_loss": round(tp_prevented, 2),
        "total_operational_cost": round(total_cost, 2),
        "net_savings_vs_no_model": round(net_savings, 2),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    amounts: np.ndarray | None = None,
    fpr_targets: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05),
    k_targets: tuple[int, ...] = (20, 50, 100),
    is_probability: bool = True,
) -> dict[str, Any]:
    """Compute the full Phase 3 imbalanced classification & operational metrics suite."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_s = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_s >= threshold).astype(np.int32)

    has_two_classes = len(np.unique(y_t)) == 2
    pr_auc = float(average_precision_score(y_t, y_s)) if has_two_classes else 0.0
    roc_auc = float(roc_auc_score(y_t, y_s)) if has_two_classes else None

    tp = int(((y_pred == 1) & (y_t == 1)).sum())
    fp = int(((y_pred == 1) & (y_t == 0)).sum())
    fn = int(((y_pred == 0) & (y_t == 1)).sum())
    tn = int(((y_pred == 0) & (y_t == 0)).sum())

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_t)),
        "n_positives": int(y_t.sum()),
        "prevalence": round(float(y_t.mean()), 6) if len(y_t) > 0 else 0.0,
        "threshold": round(float(threshold), 6),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "f1": round(float(f1_score(y_t, y_pred, zero_division=0)), 6),
        "f2": round(float(fbeta_score(y_t, y_pred, beta=2.0, zero_division=0)), 6),
        "precision": round(tp / (tp + fp), 6) if (tp + fp) > 0 else 0.0,
        "recall": round(tp / (tp + fn), 6) if (tp + fn) > 0 else 0.0,
        "fpr": round(fp / (fp + tn), 6) if (fp + tn) > 0 else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }

    for fpr_t in fpr_targets:
        label = f"recall_at_fpr_{str(fpr_t).replace('.', '_')}"
        metrics[label] = round(recall_at_fixed_fpr(y_t, y_s, fpr_t), 6)

    for k in k_targets:
        prec_k, eff_k = precision_at_k(y_t, y_s, k)
        metrics[f"precision_at_{k}"] = round(prec_k, 6)
        if eff_k != k:
            metrics[f"precision_at_{k}_effective_k"] = eff_k

    if is_probability:
        y_p = np.clip(y_s, 0.0, 1.0)
        metrics["brier_score"] = round(float(brier_score_loss(y_t, y_p)), 6)
        metrics["ece"] = round(expected_calibration_error(y_t, y_p), 6)

    metrics["cost_analysis"] = compute_financial_cost_metrics(y_t, y_pred, amounts=amounts)
    return metrics


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute stratified bootstrap confidence interval for a ranking metric."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        val = float(metric_fn(y_t, y_s))
        return {"point_estimate": round(val, 6), "ci_lower": round(val, 6), "ci_upper": round(val, 6)}

    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        vals.append(float(metric_fn(y_t[idx], y_s[idx])))

    lo = float(np.percentile(vals, 100 * (alpha / 2.0)))
    hi = float(np.percentile(vals, 100 * (1.0 - alpha / 2.0)))
    point = float(metric_fn(y_t, y_s))
    return {
        "point_estimate": round(point, 6),
        "ci_lower": round(lo, 6),
        "ci_upper": round(hi, 6),
    }
