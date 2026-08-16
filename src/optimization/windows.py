"""Build per-time-window (sources, sinks) dicts from the imbalance table, and a fast
cost-function factory backed by the empirical cost matrix (src.optimization.cost_matrix).
"""
from __future__ import annotations

import pandas as pd


def build_time_windows(imbalance_df: pd.DataFrame, min_magnitude: float = 1.0):
    """Returns a list of (time_bin, sources_dict, sinks_dict)."""
    windows = []
    for tb, sub in imbalance_df.groupby("time_bin"):
        deficits = sub[sub["imbalance_confidence_weighted"] > min_magnitude]
        surpluses = sub[sub["imbalance_confidence_weighted"] < -min_magnitude]
        if len(deficits) == 0 or len(surpluses) == 0:
            continue
        sinks = dict(zip(deficits["zone"], deficits["imbalance_confidence_weighted"]))
        sources = dict(zip(surpluses["zone"], -surpluses["imbalance_confidence_weighted"]))
        windows.append((tb, sources, sinks))
    return windows


class CostFn:
    """Picklable callable (plain closures are NOT reliably picklable under the
    multiprocessing `spawn` context used throughout this project) — needed so the cost
    function can be sent to worker processes in Kernel 2's parallel implementation."""

    def __init__(self, observed_map, borough_map, zone_borough, citywide_avg):
        self.observed_map = observed_map
        self.borough_map = borough_map
        self.zone_borough = zone_borough
        self.citywide_avg = citywide_avg

    def __call__(self, pu, do):
        key = (pu, do)
        if key in self.observed_map:
            return self.observed_map[key]
        bkey = (self.zone_borough.get(pu), self.zone_borough.get(do))
        if bkey in self.borough_map:
            return self.borough_map[bkey]
        return self.citywide_avg


def make_cost_fn(observed_df, borough_avg_df, zone_borough, citywide_avg):
    observed_map = {
        (r.PULocationID, r.DOLocationID): r.avg_distance for r in observed_df.itertuples()
    }
    borough_map = {
        (r.pu_borough, r.do_borough): r.borough_avg_distance for r in borough_avg_df.itertuples()
    }
    return CostFn(observed_map, borough_map, zone_borough, citywide_avg)
