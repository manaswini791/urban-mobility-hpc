"""Kernel 1: spatio-temporal aggregation — shared logic used by sequential, multiprocessing,
and MPI implementations so that all three are provably computing the same thing.

Decomposition unit: one Parquet file (one synthetic/real "month"). Each worker independently
loads + cleans + aggregates its assigned file(s) into a small partial (zone, time_bin) ->
(demand_count, supply_count) table. A final reduction step sums the partial tables. This is
the map-reduce / data-parallel pattern described in docs/architecture.md.
"""
from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data.ingest import load_and_clean  # noqa: E402


def aggregate_one_file(path: str, bin_minutes: int = 30) -> pd.DataFrame:
    """Load, clean, and aggregate ONE file into zone x time-bin demand/supply partial counts.

    Returns a tidy DataFrame with columns: [time_bin, zone, demand_count, supply_count].
    demand_count = pickups originating in `zone` during `time_bin`.
    supply_count = dropoffs completing in `zone` during `time_bin` (the DERIVED supply
    proxy — see docs/limitations.md: this is never claimed to be a real idle-vehicle count).
    """
    df, _report = load_and_clean(path)
    if len(df) == 0:
        return pd.DataFrame(columns=["time_bin", "zone", "demand_count", "supply_count"])

    freq = f"{bin_minutes}min"
    pu_bin = df["pickup_datetime"].dt.floor(freq)
    do_bin = df["dropoff_datetime"].dt.floor(freq)

    demand = (
        pd.DataFrame({"time_bin": pu_bin, "zone": df["PULocationID"]})
        .groupby(["time_bin", "zone"], observed=True)
        .size()
        .rename("demand_count")
    )
    supply = (
        pd.DataFrame({"time_bin": do_bin, "zone": df["DOLocationID"]})
        .groupby(["time_bin", "zone"], observed=True)
        .size()
        .rename("supply_count")
    )
    merged = pd.concat([demand, supply], axis=1).fillna(0).reset_index()
    merged["demand_count"] = merged["demand_count"].astype("int64")
    merged["supply_count"] = merged["supply_count"].astype("int64")
    return merged


def reduce_partials(partials: list[pd.DataFrame]) -> pd.DataFrame:
    """Sum partial (time_bin, zone) tables into the final global aggregate."""
    non_empty = [p for p in partials if len(p) > 0]
    if not non_empty:
        return pd.DataFrame(columns=["time_bin", "zone", "demand_count", "supply_count"])
    allp = pd.concat(non_empty, ignore_index=True)
    out = allp.groupby(["time_bin", "zone"], observed=True, as_index=False)[["demand_count", "supply_count"]].sum()
    return out.sort_values(["time_bin", "zone"]).reset_index(drop=True)
