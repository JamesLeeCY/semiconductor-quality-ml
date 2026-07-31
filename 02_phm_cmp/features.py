"""Hand-crafted trajectory features for CMP virtual metrology.

Track 1 of the spec's two-track comparison: compress each polishing run into
time-domain and frequency-domain descriptors, then let a tree model do the
rest. The alternative (a 1D-CNN/LSTM over raw trajectories) is track 2 in M4;
both must run under the same split and the same metric for the comparison to
mean anything.

The feature vocabulary is deliberately physical rather than exhaustive:
level (mean/median), spread (std/IQR), extremes, trend (slope), shape
(skew/kurtosis), endpoints, and how much of the signal's energy sits at low
vs high frequency.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from prepare import CONTEXT_COLS, KEY, SIGNAL_COLS, WEAR_COLS


def _time_domain(x: np.ndarray) -> dict[str, float]:
    n = len(x)
    if n == 0 or not np.isfinite(x).any():
        return {k: np.nan for k in
                ("mean", "std", "min", "max", "median", "iqr", "slope",
                 "skew", "kurt", "first", "last", "delta")}
    x = x[np.isfinite(x)]
    q75, q25 = np.percentile(x, [75, 25])
    t = np.arange(len(x), dtype=float)
    slope = np.polyfit(t, x, 1)[0] if len(x) > 1 and np.ptp(x) > 0 else 0.0
    return {
        "mean": float(np.mean(x)), "std": float(np.std(x)),
        "min": float(np.min(x)), "max": float(np.max(x)),
        "median": float(np.median(x)), "iqr": float(q75 - q25),
        "slope": float(slope),
        "skew": float(stats.skew(x)) if np.ptp(x) > 0 else 0.0,
        "kurt": float(stats.kurtosis(x)) if np.ptp(x) > 0 else 0.0,
        "first": float(x[0]), "last": float(x[-1]),
        "delta": float(x[-1] - x[0]),
    }


def _freq_domain(x: np.ndarray) -> dict[str, float]:
    """Spectral centroid and low-band energy share.

    A polishing run that is smooth and a run that chatters can share a mean
    and differ entirely in where their energy sits.
    """
    x = x[np.isfinite(x)]
    if len(x) < 8 or np.ptp(x) == 0:
        return {"spec_centroid": np.nan, "low_band_ratio": np.nan,
                "spec_entropy": np.nan}
    xd = x - x.mean()
    power = np.abs(np.fft.rfft(xd)) ** 2
    freqs = np.fft.rfftfreq(len(xd))
    total = power.sum()
    if total <= 0:
        return {"spec_centroid": 0.0, "low_band_ratio": 1.0, "spec_entropy": 0.0}
    p = power / total
    low = freqs <= 0.1  # slowest 10% of the band
    return {
        "spec_centroid": float((freqs * p).sum()),
        "low_band_ratio": float(p[low].sum()),
        "spec_entropy": float(-(p[p > 0] * np.log(p[p > 0])).sum()),
    }


def extract_features(traj: pd.DataFrame, progress_every: int = 500) -> pd.DataFrame:
    """One feature row per (WAFER_ID, STAGE) run."""
    rows = []
    groups = traj.groupby(KEY, sort=False)
    for i, (key, g) in enumerate(groups):
        g = g.sort_values("TIMESTAMP")
        rec: dict[str, object] = dict(zip(KEY, key))
        rec["n_samples"] = len(g)
        rec["duration"] = float(g["TIMESTAMP"].max() - g["TIMESTAMP"].min())
        rec["sample_rate"] = rec["n_samples"] / max(rec["duration"], 1e-9)

        for col in SIGNAL_COLS:
            x = g[col].to_numpy(dtype=float)
            for k, v in _time_domain(x).items():
                rec[f"{col}__{k}"] = v
            for k, v in _freq_domain(x).items():
                rec[f"{col}__{k}"] = v

        # wear state is ~constant within a run: its level is the feature
        for col in WEAR_COLS:
            rec[f"{col}__mean"] = float(g[col].mean())

        for col in CONTEXT_COLS:
            m = g[col].mode()
            rec[col] = float(m.iloc[0]) if len(m) else np.nan

        rows.append(rec)
        if progress_every and (i + 1) % progress_every == 0:
            print(f"    {i + 1:,} runs featurised", flush=True)

    feats = pd.DataFrame(rows)
    feats["STAGE_is_B"] = (feats["STAGE"] == "B").astype(int)
    return feats


def feature_columns(feats: pd.DataFrame) -> list[str]:
    """Model inputs: everything except identifiers and the raw STAGE string."""
    drop = set(KEY) | {"AVG_REMOVAL_RATE", "t_start", "t_end"}
    return [c for c in feats.columns
            if c not in drop and feats[c].dtype != object]
