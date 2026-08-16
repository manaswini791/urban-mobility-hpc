"""Feature engineering for the zone x time-bin demand forecaster.

Every feature is either a calendar feature (derived from the timestamp) or a LAGGED
statistic (available strictly before the prediction time), so there is no leakage from
the target bin into its own features.
"""
from __future__ import annotations

import json
import pandas as pd
import numpy as np


def _complete_grid(agg: pd.DataFrame, bin_minutes: int) -> pd.DataFrame:
    """Fill in (time_bin, zone) combinations with zero demand/supply that never appear
    in the raw aggregate (a zone-hour with no trips is a real zero, not a missing value)."""
    all_bins = pd.date_range(agg["time_bin"].min(), agg["time_bin"].max(), freq=f"{bin_minutes}min")
    all_zones = sorted(agg["zone"].unique())
    full_index = pd.MultiIndex.from_product([all_bins, all_zones], names=["time_bin", "zone"])
    full = agg.set_index(["time_bin", "zone"]).reindex(full_index).reset_index()
    full["demand_count"] = full["demand_count"].fillna(0)
    full["supply_count"] = full["supply_count"].fillna(0)
    return full


def build_feature_table(
    agg: pd.DataFrame,
    bin_minutes: int = 30,
    neighbors: dict | None = None,
    n_lags: int = 3,
) -> pd.DataFrame:
    bins_per_day = int(24 * 60 / bin_minutes)
    bins_per_week = bins_per_day * 7

    full = _complete_grid(agg, bin_minutes)
    full = full.sort_values(["zone", "time_bin"]).reset_index(drop=True)

    g = full.groupby("zone", group_keys=False)

    for lag in range(1, n_lags + 1):
        full[f"lag_{lag}"] = g["demand_count"].shift(lag)
    full["lag_1day"] = g["demand_count"].shift(bins_per_day)
    full["lag_1week"] = g["demand_count"].shift(bins_per_week)
    full["roll_mean_4"] = g["demand_count"].shift(1).rolling(4, min_periods=1).mean().reset_index(level=0, drop=True) \
        if False else g["demand_count"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    full["supply_lag_1"] = g["supply_count"].shift(1)

    full["hour"] = full["time_bin"].dt.hour
    full["dow"] = full["time_bin"].dt.dayofweek
    full["is_weekend"] = (full["dow"] >= 5).astype(int)
    full["hour_sin"] = np.sin(2 * np.pi * full["hour"] / 24)
    full["hour_cos"] = np.cos(2 * np.pi * full["hour"] / 24)
    full["dow_sin"] = np.sin(2 * np.pi * full["dow"] / 7)
    full["dow_cos"] = np.cos(2 * np.pi * full["dow"] / 7)

    if neighbors:
        # neighbor lag-1 demand: mean of each zone's top-k OD-flow neighbors' demand at t-1
        lag1 = full.set_index(["zone", "time_bin"])["lag_1"]
        neigh_vals = []
        zone_to_time = full.groupby("zone")
        # vectorized-ish: build per-zone series once, then average neighbor series aligned on time_bin
        lag1_by_zone = {z: s.set_index("time_bin")["lag_1"] for z, s in full[["zone", "time_bin", "lag_1"]].groupby("zone")}
        neighbor_feature = pd.Series(index=full.index, dtype=float)
        for zone, idxs in full.groupby("zone").groups.items():
            neigh_zones = neighbors.get(str(zone), neighbors.get(zone, []))
            if not neigh_zones:
                continue
            series_list = [lag1_by_zone[z] for z in neigh_zones if z in lag1_by_zone]
            if not series_list:
                continue
            neigh_mean = pd.concat(series_list, axis=1).mean(axis=1)
            times = full.loc[idxs, "time_bin"]
            neighbor_feature.loc[idxs] = neigh_mean.reindex(times).values
        full["neighbor_demand_lag1"] = neighbor_feature.fillna(0)
    else:
        full["neighbor_demand_lag1"] = 0.0

    return full


FEATURE_COLUMNS = [
    "lag_1", "lag_2", "lag_3", "lag_1day", "lag_1week", "roll_mean_4", "supply_lag_1",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "neighbor_demand_lag1",
]
TARGET_COLUMN = "demand_count"


def train_test_split_by_time(full: pd.DataFrame, test_frac: float = 0.15):
    cutoff = full["time_bin"].quantile(1 - test_frac)
    train = full[full["time_bin"] < cutoff].dropna(subset=FEATURE_COLUMNS)
    test = full[full["time_bin"] >= cutoff].dropna(subset=FEATURE_COLUMNS)
    return train, test
