"""
metrics.py
----------
Ranking metrics shared by every B4E model: average precision (primary), ROC-AUC, and
alert-budget precision and recall. Paired seed contrasts reuse src.ibm_aml.multipna_view.paired.
"""
from __future__ import annotations

import numpy as np

BUDGETS = (100, 500, 1000)


def average_precision(labels, scores):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(np.asarray(labels), np.asarray(scores)))


def top_k(scores, k):
    """Indices of the k highest scores; ties broken by position (stable)."""
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")[:k]


def alert_metrics(labels, scores):
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    if len(labels) != len(scores):
        raise ValueError("labels and scores differ in length")
    if not 0 < labels.sum() < len(labels):
        raise ValueError("Both classes are needed")
    out = {"ap": average_precision(labels, scores), "roc_auc": float(roc_auc_score(labels, scores)),
           "prevalence": float(labels.mean()), "positives": int(labels.sum()), "n": int(len(labels))}
    for k in BUDGETS:
        hits = int(labels[top_k(scores, k)].sum())
        out[f"p_at_{k}"] = hits / k
        out[f"r_at_{k}"] = hits / int(labels.sum())
    return out


def paired(deltas):
    from src.ibm_aml.multipna_view import paired as _paired
    result = _paired(deltas)
    result["mean_delta"] = result.pop("mean_delta_ap")
    return result
