"""Metrics and threshold selection for highly imbalanced binary classification.

Accuracy and ROC-AUC look excellent on a 0.5 % fraud rate even for weak models,
so the reports focus on PR-AUC, precision/recall at the operating threshold,
false-positive rate, and recall at a fixed false-positive budget.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def metrics_at_threshold(y_true, scores, threshold: float) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "alerts_per_1k": 1000 * (tp + fp) / len(y),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def recall_at_fpr(y_true, scores, max_fpr: float) -> float:
    """Best recall achievable while keeping the false-positive rate <= ``max_fpr``."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def ranking_metrics(y_true, scores) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "recall_at_fpr_0.1pct": recall_at_fpr(y_true, scores, 0.001),
        "recall_at_fpr_1pct": recall_at_fpr(y_true, scores, 0.01),
    }


def select_threshold(y_true, scores, strategy: str = "max_f1", target_recall: float = 0.9) -> float:
    """Choose an operating threshold. Must only ever be called on validation data."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    if strategy == "max_f1":
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
        return float(thresholds[int(np.argmax(f1))])
    if strategy == "target_recall":
        ok = np.where(recall >= target_recall)[0]
        if len(ok) == 0:
            raise ValueError(f"No threshold reaches recall >= {target_recall} on validation")
        # thresholds are increasing, so the last qualifying one is the strictest
        # threshold that still meets the recall target (fewest false alarms)
        return float(thresholds[ok[-1]])
    raise ValueError(f"Unknown threshold strategy {strategy!r}")


def evaluate(y_true, scores, threshold: float) -> dict[str, float]:
    return {**ranking_metrics(y_true, scores), **metrics_at_threshold(y_true, scores, threshold)}
