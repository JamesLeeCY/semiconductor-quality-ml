"""Statistical process control baselines.

Spec 1.3: before any ML model, establish the SPC baseline a fab engineer
would reach for first — multivariate Hotelling T² plus univariate EWMA and
CUSUM — then show where it stops being enough.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


class HotellingT2:
    """Multivariate T² control chart, fit on in-control (training) data.

    Uses the pseudo-inverse of the covariance so it stays stable when
    features are collinear (as PCA scores or raw sensors often are).
    """

    def __init__(self):
        self.mean_ = None
        self.cov_inv_ = None
        self.n_ = None
        self.p_ = None

    def fit(self, X: np.ndarray) -> "HotellingT2":
        X = np.asarray(X, dtype=float)
        self.n_, self.p_ = X.shape
        self.mean_ = X.mean(axis=0)
        cov = np.cov(X, rowvar=False)
        cov = np.atleast_2d(cov)
        self.cov_inv_ = np.linalg.pinv(cov)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """T² statistic per observation."""
        d = np.asarray(X, dtype=float) - self.mean_
        return np.einsum("ij,jk,ik->i", d, self.cov_inv_, d)

    def ucl(self, alpha: float = 0.01) -> float:
        """Upper control limit for future observations, F-distribution form."""
        n, p = self.n_, self.p_
        f = stats.f.ppf(1 - alpha, p, n - p)
        return float(p * (n + 1) * (n - 1) / (n * (n - p)) * f)


def ewma(x: np.ndarray, lam: float = 0.2,
         mu0: float | None = None, sigma0: float | None = None,
         L: float = 3.0) -> dict:
    """EWMA chart. mu0/sigma0 default to the series' own mean/std, but for a
    proper baseline pass statistics estimated on the in-control window.

    Returns dict with z (smoothed series), ucl/lcl arrays, and a boolean
    out-of-control mask.
    """
    x = np.asarray(x, dtype=float)
    mu0 = x.mean() if mu0 is None else mu0
    sigma0 = x.std(ddof=1) if sigma0 is None else sigma0
    z = np.empty_like(x)
    prev = mu0
    for i, xi in enumerate(x):
        prev = lam * xi + (1 - lam) * prev
        z[i] = prev
    i = np.arange(1, len(x) + 1)
    var = sigma0**2 * lam / (2 - lam) * (1 - (1 - lam) ** (2 * i))
    ucl = mu0 + L * np.sqrt(var)
    lcl = mu0 - L * np.sqrt(var)
    return {"z": z, "ucl": ucl, "lcl": lcl, "out": (z > ucl) | (z < lcl)}


def cusum(x: np.ndarray, mu0: float | None = None, sigma0: float | None = None,
          k: float = 0.5, h: float = 5.0) -> dict:
    """Two-sided standardized CUSUM. k = allowance (in sigmas), h = decision
    interval (in sigmas). Returns positive/negative sums and alarm mask.
    """
    x = np.asarray(x, dtype=float)
    mu0 = x.mean() if mu0 is None else mu0
    sigma0 = x.std(ddof=1) if sigma0 is None else sigma0
    z = (x - mu0) / sigma0
    s_pos = np.empty_like(z)
    s_neg = np.empty_like(z)
    sp = sn = 0.0
    for i, zi in enumerate(z):
        sp = max(0.0, sp + zi - k)
        sn = max(0.0, sn - zi - k)
        s_pos[i], s_neg[i] = sp, sn
    return {"s_pos": s_pos, "s_neg": s_neg, "out": (s_pos > h) | (s_neg > h)}
