"""Assemble PHM 2016 CMP trajectories into per-wafer-stage records.

One polishing run = one (WAFER_ID, STAGE) pair = a few hundred to a few
thousand rows of 19 process signals sampled through the run. The label,
AVG_REMOVAL_RATE, is one number per run. So the modelling unit is the
trajectory, and assembly means collapsing rows into runs without ever
mixing two runs together.

The official test labels were withheld when the challenge closed. They are
recovered from a separately published file (see README) and joined here, so
evaluation happens on the real competition test set rather than a self-made
holdout.

Run: python 02_phm_cmp/prepare.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "data"
CACHE = HERE / "cache"

TT = DATA / "training_and_test" / "2016 PHM DATA CHALLENGE CMP DATA SET"
VAL = DATA / "validation" / "2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET"

KEY = ["WAFER_ID", "STAGE"]

# Tool-wear state: effectively constant within a run, it describes how worn the
# consumables were when the run happened. This is the machine-ageing axis.
WEAR_COLS = [
    "USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE",
    "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET",
]
# Process signals that actually vary through the run — the real trajectory.
SIGNAL_COLS = [
    "PRESSURIZED_CHAMBER_PRESSURE", "MAIN_OUTER_AIR_BAG_PRESSURE",
    "CENTER_AIR_BAG_PRESSURE", "RETAINER_RING_PRESSURE",
    "RIPPLE_AIR_BAG_PRESSURE", "EDGE_AIR_BAG_PRESSURE",
    "SLURRY_FLOW_LINE_A", "SLURRY_FLOW_LINE_B", "SLURRY_FLOW_LINE_C",
    "WAFER_ROTATION", "STAGE_ROTATION", "HEAD_ROTATION",
    "DRESSING_WATER_STATUS",
]
CONTEXT_COLS = ["MACHINE_ID", "MACHINE_DATA", "CHAMBER"]


def _read_dir(folder: Path, pattern: str) -> pd.DataFrame:
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern} in {folder}")
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    print(f"  {folder.name}/{pattern}: {len(files)} files -> {len(df):,} rows")
    return df


def load_split(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (trajectory rows, labels) for 'training' or 'test'."""
    if name == "training":
        traj = _read_dir(TT / "CMP-data" / "training", "CMP-training-*.csv")
        labels = pd.read_csv(TT / "CMP-training-removalrate.csv")
    elif name == "test":
        traj = _read_dir(TT / "CMP-data" / "test", "CMP-test-*.csv")
        labels = pd.read_csv(TT / "CMP-test-removalrate.csv")
        recovered = HERE / "data" / "CMP-test-removalrate_recovered.csv"
        if recovered.exists():
            rec = pd.read_csv(recovered)
            labels = labels[KEY].merge(rec, on=KEY, how="left")
            print(f"  recovered {labels['AVG_REMOVAL_RATE'].notna().sum()}/"
                  f"{len(labels)} withheld test labels")
        else:
            raise FileNotFoundError(
                f"official test labels are withheld ('?'). Place the recovered "
                f"labels at {recovered} — see 02_phm_cmp/README.md")
    else:
        raise ValueError(name)
    labels["AVG_REMOVAL_RATE"] = pd.to_numeric(labels["AVG_REMOVAL_RATE"],
                                               errors="coerce")
    return traj, labels


def summarise(traj: pd.DataFrame, labels: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row per run: label, run metadata, and the raw trajectory kept
    alongside for feature extraction."""
    runs = traj.groupby(KEY, sort=False).agg(
        n_samples=("TIMESTAMP", "size"),
        t_start=("TIMESTAMP", "min"),
        t_end=("TIMESTAMP", "max"),
    ).reset_index()
    runs["duration"] = runs["t_end"] - runs["t_start"]

    merged = runs.merge(labels, on=KEY, how="inner")
    lost = len(runs) - len(merged)
    print(f"  {name}: {len(runs):,} runs in trajectories, {len(labels):,} labels, "
          f"{len(merged):,} matched" + (f" ({lost} unmatched runs dropped)" if lost else ""))
    return merged


def main() -> int:
    CACHE.mkdir(exist_ok=True)
    for name in ("training", "test"):
        print(f"\n=== {name} ===")
        traj, labels = load_split(name)
        runs = summarise(traj, labels, name)
        traj.to_parquet(CACHE / f"{name}_trajectories.parquet", index=False)
        runs.to_parquet(CACHE / f"{name}_runs.parquet", index=False)
        print(f"  wrote {name}_trajectories.parquet {traj.shape} "
              f"and {name}_runs.parquet {runs.shape}")
    print("\nprepare done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
