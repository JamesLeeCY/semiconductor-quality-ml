"""Smoke tests for common/ — run with `python -m pytest tests/ -q`."""
import numpy as np
import pandas as pd

from common import drift, metrics, spc, splits

rng = np.random.default_rng(42)


def _toy_scores(n=2000, pos_rate=0.05):
    y = (rng.random(n) < pos_rate).astype(int)
    score = np.clip(0.3 * y + 0.2 * rng.random(n), 0, 1)  # informative but noisy
    return y, score


def test_pr_auc_beats_random():
    y, s = _toy_scores()
    assert metrics.pr_auc(y, s) > y.mean()  # random baseline = prevalence


def test_recall_at_fpr_bounds():
    y, s = _toy_scores()
    r = metrics.recall_at_fpr(y, s, max_fpr=0.05)
    assert 0.0 <= r <= 1.0


def test_cost_curve_and_best_threshold():
    y, s = _toy_scores()
    t, c = metrics.best_threshold(y, s, cost_fn=100, cost_fp=1)
    curve = metrics.cost_curve(y, s, cost_fn=100, cost_fp=1)
    assert np.isclose(c, curve["cost"].min())
    # heavy FN cost should push the operating threshold below 0.5
    assert t < 0.5


def test_cost_curve_matches_naive_loop():
    """The fast cumulative implementation must agree with the obvious one."""
    y, s = _toy_scores(n=300, pos_rate=0.1)
    cost_fn, cost_fp = 100.0, 1.0
    curve = metrics.cost_curve(y, s, cost_fn, cost_fp)
    for _, row in curve.sample(30, random_state=0).iterrows():
        pred = (s >= row["threshold"]).astype(int)
        naive = ((pred == 0) & (y == 1)).sum() * cost_fn + \
                ((pred == 1) & (y == 0)).sum() * cost_fp
        assert np.isclose(row["cost"], naive / len(y))
        assert np.isclose(row["recall"], ((pred == 1) & (y == 1)).sum() / y.sum())


def test_best_threshold_mcc_matches_sklearn():
    from sklearn.metrics import matthews_corrcoef
    y, s = _toy_scores(n=1500, pos_rate=0.04)
    t, v = metrics.best_threshold_mcc(y, s)
    assert np.isclose(v, matthews_corrcoef(y, (s >= t).astype(int)))
    # no distinct score should beat the reported optimum
    best_seen = max(matthews_corrcoef(y, (s >= c).astype(int))
                    for c in np.unique(s))
    assert v >= best_seen - 1e-12


def test_best_threshold_mcc_no_int64_overflow_at_scale():
    """The confusion-matrix product overflows int64 past ~50k predicted
    positives; every threshold must still yield a finite MCC."""
    from sklearn.metrics import matthews_corrcoef
    n = 400_000
    y = (rng.random(n) < 0.004).astype(int)
    s = np.clip(0.25 * y + 0.2 * rng.random(n), 0, 1)
    t, v = metrics.best_threshold_mcc(y, s)
    assert np.isfinite(v) and v > 0
    assert np.isclose(v, matthews_corrcoef(y, (s >= t).astype(int)))
    # a low threshold predicts ~all positive: must score finite, not NaN->0
    lo = float(np.quantile(s, 0.05))
    assert np.isfinite(matthews_corrcoef(y, (s >= lo).astype(int)))


def test_decile_capture_perfect_ranker():
    y = np.array([0] * 90 + [1] * 10)
    s = y.astype(float)  # perfect ranking
    assert metrics.decile_capture(y, s, top_frac=0.2) == 1.0


def test_temporal_split_order():
    df = pd.DataFrame({"t": pd.date_range("2020-01-01", periods=100)})
    df = df.sample(frac=1, random_state=0)  # shuffle to prove sorting works
    tr, te = splits.temporal_split(df, "t", train_frac=0.7)
    assert len(tr) == 70 and len(te) == 30
    assert df.loc[tr, "t"].max() < df.loc[te, "t"].min()


def test_group_temporal_split_no_straddle():
    df = pd.DataFrame({
        "wafer": np.repeat(np.arange(20), 5),
        "t": np.arange(100),
    })
    tr, te = splits.group_temporal_split(df, "wafer", "t", train_frac=0.7)
    assert set(df.loc[tr, "wafer"]).isdisjoint(df.loc[te, "wafer"])


def test_hotelling_flags_shifted_points():
    X_in = rng.normal(0, 1, (500, 5))
    X_out = rng.normal(4, 1, (50, 5))  # clearly shifted
    chart = spc.HotellingT2().fit(X_in)
    ucl = chart.ucl(alpha=0.01)
    assert (chart.score(X_out) > ucl).mean() > 0.9
    assert (chart.score(X_in) > ucl).mean() < 0.05


def test_ewma_detects_mean_shift():
    x = np.concatenate([rng.normal(0, 1, 200), rng.normal(2, 1, 100)])
    res = spc.ewma(x, mu0=0.0, sigma0=1.0)
    assert res["out"][220:].mean() > 0.8
    assert res["out"][:200].mean() < 0.05


def test_cusum_detects_mean_shift():
    x = np.concatenate([rng.normal(0, 1, 200), rng.normal(1.5, 1, 100)])
    res = spc.cusum(x, mu0=0.0, sigma0=1.0)
    assert res["out"][230:].any()


def test_psi_zero_on_same_distribution():
    a = rng.normal(0, 1, 5000)
    b = rng.normal(0, 1, 5000)
    assert drift.psi(a, b) < 0.05


def test_psi_large_on_shift():
    a = rng.normal(0, 1, 5000)
    b = rng.normal(1.5, 1, 5000)
    assert drift.psi(a, b) > drift.PSI_ACT


def test_drift_trigger():
    ref = pd.DataFrame(rng.normal(0, 1, (1000, 10)),
                       columns=[f"f{i}" for i in range(10)])
    cur = ref.copy()
    cur["f0"] += 3.0
    cur["f1"] += 3.0
    rep = drift.psi_report(ref, cur)
    trig = drift.drift_trigger(rep, frac_action=0.10)
    assert trig["retrain"] is True
