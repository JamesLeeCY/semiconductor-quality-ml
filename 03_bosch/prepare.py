"""Reduce Bosch's two wide sparse CSVs into compact per-station tables.

The raw files are ~4.7 GB across 1.18M products x ~2,100 columns, but the
sparsity is structural: a product only carries readings for the stations it
actually visited (~5% of numeric cells are populated). So the first move is
not "load it all" — it is to collapse columns *by station*, which is both
the memory fix and the modelling unit the process-graph story needs.

Outputs (parquet, written once and reused):
  cache/station_times.parquet    Id + first timestamp per station
  cache/station_numeric.parquet  Id + per-station aggregates + Response

Run: python 03_bosch/prepare.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from structure import group_by_station, sort_station_keys

HERE = Path(__file__).parent
DATA = HERE / "data"
CACHE = HERE / "cache"
CHUNK = 100_000


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def reduce_dates() -> Path:
    """Collapse ~1,150 date columns to one entry timestamp per station.

    Within a station all date channels carry (near-)identical values, so the
    minimum is the moment the product entered that station.
    """
    out = CACHE / "station_times.parquet"
    if out.exists():
        _log(f"skip (exists): {out.name}")
        return out

    header = pd.read_csv(DATA / "train_date.csv", nrows=0)
    groups = group_by_station(header.columns)
    stations = sort_station_keys(groups)
    _log(f"date file: {len(header.columns)} columns -> {len(stations)} stations")

    parts = []
    reader = pd.read_csv(DATA / "train_date.csv", chunksize=CHUNK,
                         dtype={"Id": np.int64})
    for i, chunk in enumerate(reader):
        red = {"Id": chunk["Id"].to_numpy()}
        for st in stations:
            red[st] = chunk[groups[st]].min(axis=1).astype(np.float32).to_numpy()
        parts.append(pd.DataFrame(red))
        _log(f"  dates chunk {i + 1}: {len(chunk):,} rows")
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out, index=False)
    _log(f"wrote {out.name}: {df.shape}")
    return out


def reduce_numeric() -> Path:
    """Collapse ~968 measurement columns to per-station aggregates.

    Keeps the Response label. n_meas (count of non-null readings) doubles as
    the visited/not-visited indicator — see the missingness note in README.
    """
    out = CACHE / "station_numeric.parquet"
    if out.exists():
        _log(f"skip (exists): {out.name}")
        return out

    header = pd.read_csv(DATA / "train_numeric.csv", nrows=0)
    groups = group_by_station(header.columns)
    stations = sort_station_keys(groups)
    _log(f"numeric file: {len(header.columns)} columns -> {len(stations)} stations")

    parts = []
    reader = pd.read_csv(DATA / "train_numeric.csv", chunksize=CHUNK,
                         dtype={"Id": np.int64, "Response": np.int8})
    for i, chunk in enumerate(reader):
        red = {"Id": chunk["Id"].to_numpy(), "Response": chunk["Response"].to_numpy()}
        for st in stations:
            sub = chunk[groups[st]]
            red[f"{st}__n"] = sub.notna().sum(axis=1).astype(np.int16).to_numpy()
            red[f"{st}__mean"] = sub.mean(axis=1).astype(np.float32).to_numpy()
            red[f"{st}__min"] = sub.min(axis=1).astype(np.float32).to_numpy()
            red[f"{st}__max"] = sub.max(axis=1).astype(np.float32).to_numpy()
            red[f"{st}__std"] = sub.std(axis=1).astype(np.float32).to_numpy()
        parts.append(pd.DataFrame(red))
        _log(f"  numeric chunk {i + 1}: {len(chunk):,} rows")
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out, index=False)
    _log(f"wrote {out.name}: {df.shape}, fail rate {df['Response'].mean():.4%}")
    return out


def main():
    CACHE.mkdir(exist_ok=True)
    reduce_dates()
    reduce_numeric()
    _log("prepare done.")


if __name__ == "__main__":
    main()
