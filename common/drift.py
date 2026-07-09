"""Drift monitoring: PSI and KS, plus a simple retraining trigger.

Spec 1.6: every sub-project answers "what happens 3 months after
deployment?" — these utilities are that answer's plumbing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Conventional PSI reading: <0.1 stable, 0.1–0.25 moderate shift, >0.25 act.
PSI_WARN = 0.10
PSI_ACT = 0.25


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index of `actual` against `expected`.

    Bin edges are quantiles of the *expected* (reference/training)
    distribution, so the reference defines what "normal" looks like.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return np.nan
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature, PSI undefined
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_frac = np.histogram(expected, edges)[0] / len(expected)
    a_frac = np.histogram(actual, edges)[0] / len(actual)
    eps = 1e-6
    e_frac = np.clip(e_frac, eps, None)
    a_frac = np.clip(a_frac, eps, None)
    return float(np.sum((a_frac - e_frac) * np.log(a_frac / e_frac)))


def psi_report(reference: pd.DataFrame, current: pd.DataFrame,
               cols: list[str] | None = None, bins: int = 10) -> pd.DataFrame:
    """Per-feature PSI of `current` vs `reference`, sorted worst-first."""
    cols = cols if cols is not None else list(reference.columns)
    rows = [{"feature": c, "psi": psi(reference[c].to_numpy(),
                                      current[c].to_numpy(), bins)}
            for c in cols]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False)
    out["level"] = pd.cut(out["psi"], [-np.inf, PSI_WARN, PSI_ACT, np.inf],
                          labels=["stable", "moderate", "action"])
    return out.reset_index(drop=True)


def ks_report(reference: pd.DataFrame, current: pd.DataFrame,
              cols: list[str] | None = None) -> pd.DataFrame:
    """Two-sample KS test per feature."""
    cols = cols if cols is not None else list(reference.columns)
    rows = []
    for c in cols:
        a = reference[c].dropna().to_numpy()
        b = current[c].dropna().to_numpy()
        if len(a) and len(b):
            stat, p = stats.ks_2samp(a, b)
        else:
            stat, p = np.nan, np.nan
        rows.append({"feature": c, "ks_stat": stat, "p_value": p})
    return pd.DataFrame(rows).sort_values("ks_stat", ascending=False).reset_index(drop=True)


def drift_trigger(psi_df: pd.DataFrame, frac_action: float = 0.10) -> dict:
    """Simple retraining trigger: fire when more than `frac_action` of
    monitored features sit in the PSI 'action' band.
    """
    n = len(psi_df)
    n_action = int((psi_df["level"] == "action").sum())
    return {
        "n_features": n,
        "n_action": n_action,
        "frac_action": n_action / n if n else np.nan,
        "retrain": bool(n and n_action / n > frac_action),
    }
