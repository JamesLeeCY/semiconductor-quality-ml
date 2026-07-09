"""Evaluation metrics shared across all three sub-projects.

Design rule (spec 1.2): classification thresholds are derived from an
expected-cost curve, never defaulted to 0.5. Accuracy is deliberately
absent — it is meaningless on the imbalance levels of SECOM (~6.6% fail)
and Bosch (<1% fail).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    matthews_corrcoef,
    roc_curve,
)


def pr_auc(y_true, y_score) -> float:
    """Area under the precision-recall curve (average precision)."""
    return float(average_precision_score(y_true, y_score))


def recall_at_fpr(y_true, y_score, max_fpr: float = 0.01) -> float:
    """Best achievable recall while keeping false-positive rate <= max_fpr.

    In fab terms: how many bad wafers we catch while sending at most
    `max_fpr` of good wafers to needless re-inspection.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def expected_cost(y_true, y_pred, cost_fn: float, cost_fp: float,
                  per_sample: bool = True) -> float:
    """Total (or per-sample) cost of a hard prediction under an asymmetric
    cost matrix. cost_fn = escaped bad wafer, cost_fp = good wafer sent to
    re-inspection; typically cost_fn >> cost_fp.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = fn * cost_fn + fp * cost_fp
    return float(total / len(y_true)) if per_sample else float(total)


def cost_curve(y_true, y_score, cost_fn: float, cost_fp: float,
               n_thresholds: int = 200) -> pd.DataFrame:
    """Sweep decision thresholds and compute expected per-sample cost.

    Returns a DataFrame with columns [threshold, cost, recall, fpr];
    the cost-minimising row is where the operating point should sit.
    """
    thresholds = np.unique(np.concatenate([
        np.linspace(0, 1, n_thresholds), np.asarray(y_score, dtype=float)
    ]))
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos, neg = (y_true == 1).sum(), (y_true == 0).sum()
    rows = []
    for t in thresholds:
        pred = (y_score >= t).astype(int)
        fn = ((pred == 0) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        rows.append({
            "threshold": t,
            "cost": (fn * cost_fn + fp * cost_fp) / len(y_true),
            "recall": (pos - fn) / pos if pos else np.nan,
            "fpr": fp / neg if neg else np.nan,
        })
    return pd.DataFrame(rows)


def best_threshold(y_true, y_score, cost_fn: float, cost_fp: float) -> tuple[float, float]:
    """(threshold, per-sample cost) minimising expected cost."""
    curve = cost_curve(y_true, y_score, cost_fn, cost_fp)
    row = curve.loc[curve["cost"].idxmin()]
    return float(row["threshold"]), float(row["cost"])


def mcc(y_true, y_pred) -> float:
    """Matthews correlation coefficient (Bosch competition metric)."""
    return float(matthews_corrcoef(y_true, y_pred))


def f2(y_true, y_pred) -> float:
    """F-beta with beta=2: recall weighted 4x over precision."""
    return float(fbeta_score(y_true, y_pred, beta=2))


def decile_capture(y_true, y_score, top_frac: float = 0.2) -> float:
    """Fraction of all true fails captured by inspecting only the
    top `top_frac` highest-risk items (business metric, spec 4.4).
    """
    y_true = np.asarray(y_true)
    order = np.argsort(np.asarray(y_score))[::-1]
    k = max(1, int(round(top_frac * len(y_true))))
    return float(y_true[order[:k]].sum() / max(1, y_true.sum()))


def classification_report_at(y_true, y_score, threshold: float,
                             cost_fn: float, cost_fp: float) -> dict:
    """All headline numbers at a given operating threshold."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "pr_auc": pr_auc(y_true, y_score),
        "recall": tp / (tp + fn) if (tp + fn) else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "f2": f2(y_true, y_pred),
        "mcc": mcc(y_true, y_pred),
        "expected_cost": expected_cost(y_true, y_pred, cost_fn, cost_fp),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
