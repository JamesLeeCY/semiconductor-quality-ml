"""Show what a CMP run actually looks like, and how stage A differs from B.

This is the figure that justifies treating the data as time series at all: if
runs were flat, per-run averages would be sufficient and the whole L2 layer
would collapse into another tabular problem.

Run: python 02_phm_cmp/plot_trajectories.py   (needs prepare.py output)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
CACHE = HERE / "cache"
FIGS = HERE / "figures"

SHOW = [
    "PRESSURIZED_CHAMBER_PRESSURE",
    "RETAINER_RING_PRESSURE",
    "CENTER_AIR_BAG_PRESSURE",
    "SLURRY_FLOW_LINE_A",
    "WAFER_ROTATION",
    "HEAD_ROTATION",
]
N_RUNS = 12


def main():
    FIGS.mkdir(exist_ok=True)
    traj = pd.read_parquet(CACHE / "training_trajectories.parquet")
    runs = pd.read_parquet(CACHE / "training_runs.parquet")
    runs = runs[runs["AVG_REMOVAL_RATE"] <= 200]

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(SHOW), 2, figsize=(13, 2.1 * len(SHOW)),
                             sharex="col")
    for j, stage in enumerate(["A", "B"]):
        pool = runs[runs["STAGE"] == stage]
        pick = pool.iloc[rng.choice(len(pool), size=min(N_RUNS, len(pool)),
                                    replace=False)]
        sub = traj[traj["STAGE"] == stage]
        for i, col in enumerate(SHOW):
            ax = axes[i, j]
            for _, r in pick.iterrows():
                g = sub[sub["WAFER_ID"] == r["WAFER_ID"]].sort_values("TIMESTAMP")
                if g.empty:
                    continue
                t = np.linspace(0, 1, len(g))  # normalised run progress
                ax.plot(t, g[col].to_numpy(), lw=0.8, alpha=0.6)
            if j == 0:
                ax.set_ylabel(col.replace("_", " ").lower(), fontsize=7.5)
            if i == 0:
                ax.set_title(f"stage {stage}  ({len(pool):,} runs)", fontsize=11)
            if i == len(SHOW) - 1:
                ax.set_xlabel("run progress (normalised)")
            ax.tick_params(labelsize=7)
    fig.suptitle("CMP process signals within a polishing run — 12 random runs per stage\n"
                 "runs are not flat, and stage A and B have visibly different shapes",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(FIGS / "sensor_trajectories.png", dpi=150)
    plt.close(fig)
    print(f"wrote {FIGS / 'sensor_trajectories.png'}")

    # --- MRR distribution by stage, and against tool wear
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    for stage, color in [("A", "steelblue"), ("B", "darkorange")]:
        s = runs[runs["STAGE"] == stage]["AVG_REMOVAL_RATE"]
        ax.hist(s, bins=45, alpha=0.6, color=color, label=f"stage {stage} (n={len(s):,})")
    ax.set(xlabel="AVG_REMOVAL_RATE", ylabel="# runs",
           title="MRR is bimodal, and the modes are the two stages")
    ax.legend(fontsize=8)

    ax = axes[1]
    lengths = traj.groupby(["WAFER_ID", "STAGE"]).size().rename("n").reset_index()
    for stage, color in [("A", "steelblue"), ("B", "darkorange")]:
        ax.hist(lengths[lengths["STAGE"] == stage]["n"], bins=45, alpha=0.6,
                color=color, label=f"stage {stage}")
    ax.set(xlabel="samples per run", ylabel="# runs",
           title="Runs vary in length — features must be length-invariant")
    ax.legend(fontsize=8)

    ax = axes[2]
    wear = traj.groupby(["WAFER_ID", "STAGE"])["USAGE_OF_POLISHING_TABLE"].mean()
    j = runs.set_index(["WAFER_ID", "STAGE"]).join(wear.rename("wear")).dropna()
    ax.scatter(j["wear"], j["AVG_REMOVAL_RATE"], s=9, alpha=0.4,
               color="steelblue", edgecolors="none")
    ax.set(xlabel="polishing-table usage", ylabel="AVG_REMOVAL_RATE",
           title="Removal rate vs consumable wear\n(the machine-ageing axis)")
    fig.tight_layout()
    fig.savefig(FIGS / "eda_mrr_and_wear.png", dpi=150)
    plt.close(fig)
    print(f"wrote {FIGS / 'eda_mrr_and_wear.png'}")


if __name__ == "__main__":
    main()
