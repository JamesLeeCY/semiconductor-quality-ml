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


def cost_curve(y_true, y_score, cost_fn: float, cost_fp: float) -> pd.DataFrame:
    """Sweep decision thresholds and compute expected per-sample cost.

    Returns a DataFrame with columns [threshold, cost, recall, fpr];
    the cost-minimising row is where the operating point should sit.

    Computed by sorting once and taking cumulative sums rather than
    re-scoring at every candidate threshold — the naive loop is O(n²) and
    becomes unusable on the million-row datasets in this repo.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    pos, neg = int((y_true == 1).sum()), int((y_true == 0).sum())

    order = np.argsort(-y_score, kind="stable")
    s = y_score[order]
    tp = np.cumsum(y_true[order] == 1)
    k = np.arange(1, n + 1)
    fp = k - tp
    fn = pos - tp

    # keep only the last index of each tied score: that is the real operating
    # point for threshold >= s, since ties are all predicted together
    keep = np.r_[np.diff(s) != 0, True]
    thr, tp, fp, fn = s[keep], tp[keep], fp[keep], fn[keep]

    # prepend the "predict nothing positive" point
    thr = np.r_[np.nextafter(s[0], np.inf), thr]
    tp = np.r_[0, tp]
    fp = np.r_[0, fp]
    fn = np.r_[pos, fn]

    return pd.DataFrame({
        "threshold": thr,
        "cost": (fn * cost_fn + fp * cost_fp) / n,
        "recall": tp / pos if pos else np.nan,
        "fpr": fp / neg if neg else np.nan,
    })


def best_threshold(y_true, y_score, cost_fn: float, cost_fp: float) -> tuple[float, float]:
    """(threshold, per-sample cost) minimising expected cost."""
    curve = cost_curve(y_true, y_score, cost_fn, cost_fp)
    row = curve.loc[curve["cost"].idxmin()]
    return float(row["threshold"]), float(row["cost"])


def mcc(y_true, y_pred) -> float:
    """Matthews correlation coefficient (Bosch competition metric)."""
    return float(matthews_corrcoef(y_true, y_pred))


def best_threshold_mcc(y_true, y_score) -> tuple[float, float]:
    """(threshold, MCC) maximising MCC over every distinct score.

    MCC needs a hard label, so a competition score is only defined once a
    threshold is fixed. Select it on validation, never on test. Evaluated
    from cumulative confusion-matrix counts so it scales to millions of rows.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    pos, neg = int((y_true == 1).sum()), int((y_true == 0).sum())

    order = np.argsort(-y_score, kind="stable")
    s = y_score[order]
    tp = np.cumsum(y_true[order] == 1)
    fp = np.arange(1, len(s) + 1) - tp
    keep = np.r_[np.diff(s) != 0, True]
    thr, tp, fp = s[keep], tp[keep], fp[keep]
    fn, tn = pos - tp, neg - fp

    # promote to float before multiplying: the four-way product overflows int64
    # above ~50k predicted positives, which silently turned the denominator
    # negative and zeroed out those thresholds.
    tp_f, fp_f, fn_f, tn_f = (a.astype(np.float64) for a in (tp, fp, fn, tn))
    denom = np.sqrt((tp_f + fp_f) * (tp_f + fn_f) * (tn_f + fp_f) * (tn_f + fn_f))
    with np.errstate(invalid="ignore", divide="ignore"):
        mcc_vals = np.where(denom > 0, (tp_f * tn_f - fp_f * fn_f) / denom, 0.0)
    i = int(np.argmax(mcc_vals))
    return float(thr[i]), float(mcc_vals[i])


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
