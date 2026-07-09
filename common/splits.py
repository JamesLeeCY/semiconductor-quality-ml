"""Leakage-safe data splitting.

Spec red line (1.4 / 8.3): all three datasets carry timestamps, so random
splits leak future information into training and overstate performance.
Everything here splits on time, and — where one physical unit yields many
rows (PHM wafers) — on group as well.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_split(df: pd.DataFrame, time_col: str | None = None,
                   train_frac: float = 0.7) -> tuple[pd.Index, pd.Index]:
    """Sort by `time_col` (or keep given order if None) and split the first
    `train_frac` into train, the remainder into test. Returns (train_idx,
    test_idx) as index labels into the original frame.
    """
    order = df.sort_values(time_col).index if time_col else df.index
    n_train = int(round(train_frac * len(order)))
    return order[:n_train], order[n_train:]


def group_temporal_split(df: pd.DataFrame, group_col: str, time_col: str,
                         train_frac: float = 0.7) -> tuple[pd.Index, pd.Index]:
    """Group-aware temporal split: groups (e.g. wafers) are ordered by their
    first timestamp and assigned whole to train or test, so no group ever
    straddles the boundary.
    """
    first_seen = df.groupby(group_col)[time_col].min().sort_values()
    groups = first_seen.index.to_numpy()
    n_train = int(round(train_frac * len(groups)))
    train_groups = set(groups[:n_train])
    in_train = df[group_col].isin(train_groups)
    return df.index[in_train], df.index[~in_train]


def temporal_folds(df: pd.DataFrame, time_col: str | None = None,
                   n_folds: int = 3, min_train_frac: float = 0.4):
    """Expanding-window folds for time-ordered cross-validation.

    Yields (train_idx, valid_idx) pairs where each validation block lies
    strictly after its training window.
    """
    order = df.sort_values(time_col).index if time_col else df.index
    n = len(order)
    start = int(min_train_frac * n)
    block = (n - start) // n_folds
    for i in range(n_folds):
        cut = start + i * block
        end = n if i == n_folds - 1 else cut + block
        yield order[:cut], order[cut:end]
