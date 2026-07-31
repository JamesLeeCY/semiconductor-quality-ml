"""Bosch failure prediction: does the process graph earn its keep?

The experiment is an ablation, not a leaderboard run:
  (A) station aggregates only          — what a tabular model sees
  (B) + path & graph features          — what the reconstructed flow adds

Everything is fit on a temporal split, and every quantity derived from the
label (station/path fail-rate encodings) is computed on the training window
only — otherwise the graph features would simply be leaked labels.

Run: python 03_bosch/run_model.py   (needs prepare.py + build_graph.py output)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from common import metrics  # noqa: E402
from structure import parse_column  # noqa: E402

CACHE = HERE / "cache"
FIGS = HERE / "figures"
OUT = HERE / "outputs"

# Cost framing: an escaped defective part reaching the customer costs far more
# than pulling a good one for inspection. 50:1 is the conservative end of the
# automotive warranty-vs-inspection ratio.
COST_FN = 50.0
COST_FP = 1.0
SMOOTH = 200.0  # target-encoding prior strength


def build_features() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str], list[str]]:
    num = pd.read_parquet(CACHE / "station_numeric.parquet")
    times = pd.read_parquet(CACHE / "station_times.parquet")
    assert (num["Id"].to_numpy() == times["Id"].to_numpy()).all()

    y = num["Response"].to_numpy().astype(np.int8)
    stations = [c for c in times.columns if c != "Id"]
    T = times[stations].to_numpy(dtype=np.float32)
    visited = ~np.isnan(T)

    base_cols = [c for c in num.columns if c not in ("Id", "Response")]
    X = num[base_cols].copy()

    # --- routing / timing features (available at prediction time, no label used)
    with np.errstate(all="ignore"):
        start = np.where(visited.any(axis=1), np.nanmin(np.nan_to_num(T, nan=np.inf), axis=1), np.nan)
        end = np.where(visited.any(axis=1), np.nanmax(np.nan_to_num(T, nan=-np.inf), axis=1), np.nan)
    X["n_stations"] = visited.sum(axis=1).astype(np.int16)
    X["duration"] = (end - start).astype(np.float32)
    X["start_time"] = start.astype(np.float32)
    for line in range(4):
        idx = [i for i, s in enumerate(stations)
               if parse_column(s + "_F0")["line"] == line]
        X[f"n_stations_L{line}"] = visited[:, idx].sum(axis=1).astype(np.int16)
    routing_cols = ["n_stations", "duration"] + [f"n_stations_L{i}" for i in range(4)]

    return X, y, start, base_cols, routing_cols


def add_graph_features(X: pd.DataFrame, train_mask: np.ndarray, y: np.ndarray) -> list[str]:
    """Path/graph features whose label-derived parts are fit on train only."""
    times = pd.read_parquet(CACHE / "station_times.parquet")
    stations = [c for c in times.columns if c != "Id"]
    visited = ~np.isnan(times[stations].to_numpy(dtype=np.float32))
    pid = np.load(CACHE / "path_ids.npy")

    prior = y[train_mask].mean()

    # station fail-rate encoding, TRAIN ONLY, smoothed toward the prior
    st_n = visited[train_mask].sum(axis=0)
    st_f = (visited[train_mask] * y[train_mask, None]).sum(axis=0)
    st_rate = (st_f + SMOOTH * prior) / (st_n + SMOOTH)
    X["path_mean_station_risk"] = (visited @ st_rate) / np.maximum(1, visited.sum(axis=1))
    X["path_max_station_risk"] = (visited * st_rate).max(axis=1)

    # path-family fail-rate encoding, TRAIN ONLY
    dfp = pd.DataFrame({"pid": pid[train_mask], "y": y[train_mask]})
    agg = dfp.groupby("pid")["y"].agg(["size", "sum"])
    path_rate = ((agg["sum"] + SMOOTH * prior) / (agg["size"] + SMOOTH))
    X["path_risk"] = pd.Series(pid).map(path_rate).fillna(prior).to_numpy(dtype=np.float32)
    X["path_family_size"] = pd.Series(pid).map(agg["size"]).fillna(0).to_numpy(dtype=np.float32)

    # topology: how central are the stations this product went through
    G = nx.DiGraph()
    edges = pd.read_csv(OUT / "transition_attribution.csv")
    G.add_nodes_from(stations)
    for _, e in edges.iterrows():
        G.add_edge(e["src"], e["dst"], weight=int(e["n_products"]))
    deg = np.array([G.degree(s) for s in stations], dtype=np.float32)
    btw = nx.betweenness_centrality(G, weight=None)
    btw = np.array([btw[s] for s in stations], dtype=np.float32)
    n_vis = np.maximum(1, visited.sum(axis=1))
    X["path_mean_degree"] = (visited @ deg) / n_vis
    X["path_mean_betweenness"] = (visited @ btw) / n_vis
    X["path_max_betweenness"] = (visited * btw).max(axis=1)

    return ["path_mean_station_risk", "path_max_station_risk", "path_risk",
            "path_family_size", "path_mean_degree", "path_mean_betweenness",
            "path_max_betweenness"]


def fit_eval(name: str, cols: list[str], X: pd.DataFrame, y: np.ndarray,
             fit_m: np.ndarray, val_m: np.ndarray, test_m: np.ndarray) -> dict:
    spw = (y[fit_m] == 0).sum() / max(1, (y[fit_m] == 1).sum())
    model = XGBClassifier(
        n_estimators=400, max_depth=7, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.6, min_child_weight=5,
        reg_lambda=2.0, scale_pos_weight=spw, tree_method="hist",
        eval_metric="aucpr", n_jobs=-1, random_state=42)
    model.fit(X.loc[fit_m, cols], y[fit_m])

    val_s = model.predict_proba(X.loc[val_m, cols])[:, 1]
    thr_mcc, _ = metrics.best_threshold_mcc(y[val_m], val_s)
    thr_cost, _ = metrics.best_threshold(y[val_m], val_s, COST_FN, COST_FP)

    te_s = model.predict_proba(X.loc[test_m, cols])[:, 1]
    y_te = y[test_m]
    # oracle: best MCC achievable on test itself. Not a reportable score — it is
    # the diagnostic that separates "the model ranks better" from "the validation
    # threshold happened to land better", which MCC alone cannot distinguish.
    _, mcc_oracle = metrics.best_threshold_mcc(y_te, te_s)
    rep = {
        "model": name,
        "mcc@val_threshold": metrics.mcc(y_te, (te_s >= thr_mcc).astype(int)),
        "mcc@oracle_threshold": mcc_oracle,
        "pr_auc": metrics.pr_auc(y_te, te_s),
        "capture@20%": metrics.decile_capture(y_te, te_s, 0.2),
        "capture@5%": metrics.decile_capture(y_te, te_s, 0.05),
        "recall@1%fpr": metrics.recall_at_fpr(y_te, te_s, 0.01),
        "cost/part": metrics.expected_cost(y_te, (te_s >= thr_cost).astype(int),
                                           COST_FN, COST_FP),
        "n_features": len(cols),
    }
    rep["_model"] = model
    rep["_scores"] = te_s
    return rep


def main():
    FIGS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    X, y, start, base_cols, routing_cols = build_features()
    print(f"{len(y):,} products, fail rate {y.mean():.4%}, {X.shape[1]} raw features")

    # 582 products carry no station timestamp at all. They have no position on
    # the timeline, so a temporal split cannot place them — argsort would silently
    # dump them at the end (i.e. into test) as if they were the newest.
    known_time = ~np.isnan(start)
    if (~known_time).any():
        print(f"dropping {(~known_time).sum():,} products with no routing timestamps "
              f"({(~known_time).mean():.3%}); their fail rate {y[~known_time].mean():.3%}")

    # temporal split on the product's first timestamp
    order = np.argsort(np.where(known_time, start, np.inf), kind="stable")
    order = order[:int(known_time.sum())]
    n = len(order)
    fit_idx = order[:int(0.55 * n)]
    val_idx = order[int(0.55 * n):int(0.70 * n)]
    test_idx = order[int(0.70 * n):]
    # masks index the full frame, so dropped rows are simply in no split
    fit_m = np.zeros(len(y), bool); fit_m[fit_idx] = True
    val_m = np.zeros(len(y), bool); val_m[val_idx] = True
    test_m = np.zeros(len(y), bool); test_m[test_idx] = True
    assert not (fit_m & val_m).any() and not (val_m & test_m).any()
    assert fit_m.sum() + val_m.sum() + test_m.sum() == known_time.sum()
    print(f"split fit {fit_m.sum():,} / val {val_m.sum():,} / test {test_m.sum():,} "
          f"(fail rates {y[fit_m].mean():.3%} / {y[val_m].mean():.3%} / {y[test_m].mean():.3%})")

    graph_cols = add_graph_features(X, fit_m, y)  # encodings fit on fit-window only

    results = []
    a = fit_eval("A: station aggregates + routing", base_cols + routing_cols,
                 X, y, fit_m, val_m, test_m)
    results.append(a)
    b = fit_eval("B: + path & graph features", base_cols + routing_cols + graph_cols,
                 X, y, fit_m, val_m, test_m)
    results.append(b)

    table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                          for r in results]).set_index("model")
    table.to_csv(OUT / "model_comparison.csv")
    np.savez_compressed(CACHE / "test_scores.npz", y=y[test_m],
                        **{f"m{i}": r["_scores"] for i, r in enumerate(results)})
    print("\n=== test period ===")
    print(table.round(4).to_string())

    # --- attribution: which stations drive the risk the model found
    model = b["_model"]
    gains = model.get_booster().get_score(importance_type="gain")
    imp = (pd.DataFrame({"feature": list(gains), "gain": list(gains.values())})
           .sort_values("gain", ascending=False))
    imp["station"] = imp["feature"].str.extract(r"^(L\d+_S\d+)")
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    station_gain = (imp.dropna(subset=["station"]).groupby("station")["gain"]
                    .sum().sort_values(ascending=False).head(15))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    station_gain[::-1].plot.barh(ax=axes[0], color="steelblue")
    axes[0].set(xlabel="total XGBoost gain", ylabel="",
                title="Which stations carry the failure signal")
    top_feat = imp.head(15).set_index("feature")["gain"]
    top_feat[::-1].plot.barh(ax=axes[1], color="darkorange")
    axes[1].set(xlabel="gain", ylabel="", title="Top individual features")
    fig.tight_layout()
    fig.savefig(FIGS / "attribution_importance.png", dpi=150)
    plt.close(fig)

    # --- capture curve: the operations-facing deliverable
    fig, ax = plt.subplots(figsize=(7, 5))
    fracs = np.linspace(0.01, 1.0, 60)
    for r, color in zip(results, ["steelblue", "darkorange"]):
        caps = [metrics.decile_capture(y[test_m], r["_scores"], f) for f in fracs]
        ax.plot(fracs, caps, label=r["model"], color=color)
    ax.plot(fracs, fracs, ls=":", color="gray", label="random inspection")
    ax.set(xlabel="fraction of products inspected (highest risk first)",
           ylabel="fraction of all failures caught",
           title="Inspection capacity vs failures caught (test period)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "capture_curve.png", dpi=150)
    plt.close(fig)

    print("\n=== stations by model gain (top 10) ===")
    print(station_gain.head(10).to_string())


if __name__ == "__main__":
    main()
