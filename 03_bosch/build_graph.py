"""Rebuild the Bosch production flow graph and attribute failures to it.

Nodes are stations, edges are observed product transitions, and every product
is a path through the graph. Nothing here is given in the data — the graph is
reconstructed from column names (which station) plus date ordering (in what
order), which is the whole point: a fab's process flow has the same structure,
so the method transfers even though the parts are automotive.

Run: python 03_bosch/build_graph.py   (needs prepare.py output)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from structure import parse_column

HERE = Path(__file__).parent
CACHE = HERE / "cache"
FIGS = HERE / "figures"
OUT = HERE / "outputs"


def load_paths() -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    """-> (times df, station names, order matrix, visit counts).

    order[i, j] = index of the j-th station product i visited, in time order.
    Unvisited slots sort to the end (NaN sorts last) and are ignored via
    n_visited.
    """
    times = pd.read_parquet(CACHE / "station_times.parquet")
    stations = [c for c in times.columns if c != "Id"]
    T = times[stations].to_numpy(dtype=np.float32)
    n_visited = (~np.isnan(T)).sum(axis=1)
    order = np.argsort(T, axis=1, kind="stable").astype(np.int16)
    return times, stations, order, n_visited


def transition_counts(order: np.ndarray, n_visited: np.ndarray,
                      y: np.ndarray, n_stations: int):
    """Vectorised edge tally: for every adjacent pair in every product's path,
    count total traversals and failing traversals."""
    src_all, dst_all, fail_all = [], [], []
    max_len = int(n_visited.max())
    for j in range(max_len - 1):
        sel = n_visited > j + 1
        if not sel.any():
            break
        src_all.append(order[sel, j])
        dst_all.append(order[sel, j + 1])
        fail_all.append(y[sel])
    src = np.concatenate(src_all).astype(np.int64)
    dst = np.concatenate(dst_all).astype(np.int64)
    fail = np.concatenate(fail_all).astype(np.int64)

    code = src * n_stations + dst
    uniq, inv = np.unique(code, return_inverse=True)
    total = np.bincount(inv, minlength=len(uniq))
    fails = np.bincount(inv, weights=fail, minlength=len(uniq))
    return pd.DataFrame({
        "src": uniq // n_stations, "dst": uniq % n_stations,
        "n_products": total, "n_fails": fails.astype(np.int64),
    })


def path_ids(order: np.ndarray, n_visited: np.ndarray) -> np.ndarray:
    """Assign each product an integer id for its exact station sequence."""
    max_len = int(n_visited.max())
    padded = np.full((len(order), max_len), -1, dtype=np.int16)
    for j in range(max_len):
        sel = n_visited > j
        padded[sel, j] = order[sel, j]
    contiguous = np.ascontiguousarray(padded)
    view = contiguous.view([("", padded.dtype)] * max_len).ravel()
    _, inverse = np.unique(view, return_inverse=True)
    return inverse


def build(stations: list[str], edges: pd.DataFrame,
          node_stats: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    for i, st in enumerate(stations):
        row = node_stats.loc[i]
        G.add_node(st, throughput=int(row["n_products"]),
                   fails=int(row["n_fails"]), fail_rate=float(row["fail_rate"]),
                   line=parse_column(st + "_F0")["line"],
                   station=parse_column(st + "_F0")["station"])
    for _, e in edges.iterrows():
        G.add_edge(stations[int(e["src"])], stations[int(e["dst"])],
                   n_products=int(e["n_products"]), n_fails=int(e["n_fails"]))
    return G


def draw(G: nx.DiGraph, stations: list[str], baseline_rate: float,
         min_edge: int = 500) -> None:
    """The portfolio's signature figure.

    One product line per row, stations left to right, node size = throughput,
    colour = fail rate saturating at 3x the overall rate. The point the figure
    has to make in one glance is that risk is *not* spread evenly across the
    floor — a handful of stations carry it.
    """
    pos = {st: (G.nodes[st]["station"], -float(G.nodes[st]["line"]))
           for st in stations}
    thr = np.array([G.nodes[s]["throughput"] for s in stations], dtype=float)
    rate = np.array([G.nodes[s]["fail_rate"] for s in stations], dtype=float)

    fig = plt.figure(figsize=(18, 6.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.1, 1.0], wspace=0.16,
                          left=0.035, right=0.985, top=0.88, bottom=0.11)
    ax = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    for line in range(4):
        ax.axhspan(-line - 0.45, -line + 0.45, zorder=0,
                   color="#f7f7f7" if line % 2 == 0 else "#eeeeee")
        ax.text(-3.2, -line, f"Line {line}", ha="right", va="center",
                fontsize=11, fontweight="bold", color="#444444")

    # drop rare transitions so the dominant flow stays legible
    heavy = [(u, v) for u, v in G.edges if G.edges[u, v]["n_products"] >= min_edge]
    w = np.array([G.edges[e]["n_products"] for e in heavy], dtype=float)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=heavy, alpha=0.22,
                           edge_color="#5a5a5a",
                           width=0.3 + 3.0 * (w / w.max()) ** 0.35,
                           arrowsize=6, connectionstyle="arc3,rad=0.10",
                           node_size=0)

    # colour by lift vs the overall rate: white = at baseline, red = worse.
    # Absolute rates are all near 0.6%, so the lift encoding is what makes the
    # one genuinely bad station visible instead of "everything is green".
    sizes = 30 + 1500 * (thr / thr.max())
    lift = rate / baseline_rate
    norm = TwoSlopeNorm(vcenter=1.0, vmin=0.3, vmax=3.0)
    sc = ax.scatter([pos[s][0] for s in stations], [pos[s][1] for s in stations],
                    s=sizes, c=np.clip(lift, 0.3, 3.0), cmap="RdBu_r", norm=norm,
                    edgecolors="black", linewidths=0.7, zorder=3)

    worst = int(np.argmax(rate))
    wx, wy = pos[stations[worst]]
    ax.scatter([wx], [wy], s=sizes[worst] + 260, facecolors="none",
               edgecolors="#c0392b", linewidths=2.0, zorder=4)
    ax.annotate(f"{stations[worst]}  {rate[worst]:.2%}  ({lift[worst]:.1f}× overall)",
                xy=(wx, wy), xytext=(wx - 1, wy + 0.62), ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color="#c0392b", zorder=5,
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#c0392b"))

    cbar = fig.colorbar(sc, ax=ax, shrink=0.62, pad=0.012,
                        ticks=[0.3, 1.0, 2.0, 3.0])
    cbar.ax.set_yticklabels(["0.3×", "1× (overall)", "2×", "≥3×"])
    cbar.set_label(f"fail rate vs overall ({baseline_rate:.3%})", fontsize=9)

    for label, n in [("100k", 100_000), ("500k", 500_000), ("1.1M", 1_100_000)]:
        ax.scatter([], [], s=30 + 1500 * (n / thr.max()), c="#dddddd",
                   edgecolors="black", linewidths=0.7, label=f"{label} products")
    ax.legend(loc="upper right", frameon=False, labelspacing=1.4,
              borderpad=0.6, title="node size = throughput", fontsize=8.5,
              title_fontsize=9)

    ax.set_xlim(-6, 53)
    ax.set_ylim(-3.7, 0.9)
    ax.set_yticks([])
    ax.set_xlabel("station number  (process progression →)")
    ax.set_title("Production flow graph reconstructed from column names + timestamps\n"
                 f"nodes = stations, edges = observed transitions (≥{min_edge:,} products)",
                 fontsize=11.5)
    ax.spines[["top", "right", "left"]].set_visible(False)

    # --- companion panel: the numbers behind the colours
    top = sorted(range(len(stations)), key=lambda i: -rate[i])[:10][::-1]
    colors = ["#c0392b" if lift[i] >= 2 else "#e08a7a" if lift[i] >= 1.2 else "#9bb8d4"
              for i in top]
    ax_bar.barh([stations[i] for i in top], [rate[i] * 100 for i in top],
                color=colors, edgecolor="black", linewidth=0.5)
    ax_bar.axvline(baseline_rate * 100, color="#333333", ls="--", lw=1.2)
    ax_bar.text(baseline_rate * 100, 9.7, f" overall {baseline_rate:.2%}",
                fontsize=8.5, va="top", color="#333333")
    for k, i in enumerate(top):
        ax_bar.text(rate[i] * 100 + 0.06, k,
                    f"{lift[i]:.1f}×  (n={thr[i]:,.0f})", va="center", fontsize=8)
    ax_bar.set_xlim(0, max(rate[i] for i in top) * 100 * 1.55)
    ax_bar.set_xlabel("station fail rate (%)")
    ax_bar.set_title("Where to send an engineer first", fontsize=11.5)
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.tick_params(labelsize=8.5)

    fig.savefig(FIGS / "process_flow_graph.png", dpi=160)
    plt.close(fig)


def main():
    FIGS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    times, stations, order, n_visited = load_paths()
    resp = pd.read_parquet(CACHE / "station_numeric.parquet", columns=["Id", "Response"])
    assert (times["Id"].to_numpy() == resp["Id"].to_numpy()).all(), "Id order mismatch"
    y = resp["Response"].to_numpy().astype(np.int64)
    baseline = y.mean()
    print(f"{len(y):,} products, fail rate {baseline:.4%}, "
          f"{len(stations)} stations, median stations visited {np.median(n_visited):.0f}")

    # --- node stats: throughput and fail rate per station
    T = times[stations].to_numpy(dtype=np.float32)
    visited = ~np.isnan(T)
    node_stats = pd.DataFrame({
        "station": stations,
        "n_products": visited.sum(axis=0),
        "n_fails": (visited * y[:, None]).sum(axis=0),
    })
    node_stats["fail_rate"] = node_stats["n_fails"] / node_stats["n_products"].clip(lower=1)
    node_stats["lift_vs_overall"] = node_stats["fail_rate"] / baseline

    # --- edges
    edges = transition_counts(order, n_visited, y, len(stations))
    edges["fail_rate"] = edges["n_fails"] / edges["n_products"]
    print(f"{len(edges):,} distinct station-to-station transitions")

    G = build(stations, edges, node_stats)

    # --- centrality (the fMRI method transfer: same maths, different network)
    deg = dict(G.degree())
    btw = nx.betweenness_centrality(G, weight=None)
    node_stats["degree"] = node_stats["station"].map(deg)
    node_stats["betweenness"] = node_stats["station"].map(btw)

    # --- path families
    pid = path_ids(order, n_visited)
    paths = pd.DataFrame({"path_id": pid, "y": y})
    path_stats = paths.groupby("path_id").agg(
        n_products=("y", "size"), n_fails=("y", "sum")).reset_index()
    path_stats["fail_rate"] = path_stats["n_fails"] / path_stats["n_products"]
    print(f"{len(path_stats):,} distinct production paths")

    def path_str(p: int) -> str:
        rows = np.flatnonzero(pid == p)
        i = rows[0]
        return " -> ".join(stations[k] for k in order[i, :n_visited[i]])

    common = path_stats.nlargest(15, "n_products").copy()
    common["path"] = common["path_id"].map(path_str)
    risky = path_stats[path_stats["n_products"] >= 1000].nlargest(15, "fail_rate").copy()
    risky["path"] = risky["path_id"].map(path_str)

    draw(G, stations, baseline)

    node_stats.sort_values("fail_rate", ascending=False).to_csv(
        OUT / "station_attribution.csv", index=False)
    edges.assign(src=edges["src"].map(lambda i: stations[i]),
                 dst=edges["dst"].map(lambda i: stations[i])
                 ).sort_values("n_products", ascending=False).to_csv(
        OUT / "transition_attribution.csv", index=False)
    common.to_csv(OUT / "paths_most_common.csv", index=False)
    risky.to_csv(OUT / "paths_highest_fail_rate.csv", index=False)
    np.save(CACHE / "path_ids.npy", pid)
    with open(OUT / "graph_summary.json", "w") as f:
        json.dump({"n_products": int(len(y)), "fail_rate": float(baseline),
                   "n_stations": len(stations), "n_transitions": int(len(edges)),
                   "n_paths": int(len(path_stats)),
                   "median_stations_visited": float(np.median(n_visited))}, f, indent=2)

    print("\n=== stations by fail rate (top 10) ===")
    print(node_stats.sort_values("fail_rate", ascending=False).head(10)
          [["station", "n_products", "n_fails", "fail_rate", "lift_vs_overall",
            "degree", "betweenness"]].to_string(index=False))
    print("\n=== busiest paths ===")
    print(common[["n_products", "n_fails", "fail_rate", "path"]].head(8).to_string(index=False))
    print("\n=== riskiest paths (>=1000 products) ===")
    print(risky[["n_products", "n_fails", "fail_rate", "path"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
