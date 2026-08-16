"""Zone-pair repositioning cost matrix.

Real geographic zone centroids require the official TLC shapefile, which lives on
nyc.gov and is unreachable from this build environment (see docs/limitations.md). Instead
this project derives an EMPIRICAL cost proxy directly from observed trip data: the average
`trip_distance` actually driven between each ordered zone pair that has at least one
observed trip. This is a real, data-derived quantity — just not literal road-network
geometry — and is documented as such everywhere it is used.

For zone pairs with no observed trips (no direct route information available), a
borough-level fallback average is used, and if that too is unavailable, a conservative
citywide average distance is used as a last resort. Every fallback tier is recorded so the
optimization stage can report what fraction of its cost matrix came from real observations
vs. fallback estimates.
"""
from __future__ import annotations

import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data.ingest import load_and_clean  # noqa: E402


def build_cost_matrix(files: list[str], zones: pd.DataFrame) -> pd.DataFrame:
    """Returns a DataFrame [PULocationID, DOLocationID, avg_distance, source] where
    source in {"observed", "borough_fallback", "citywide_fallback"}."""
    parts = []
    for f in files:
        df, _ = load_and_clean(f)
        if len(df) == 0:
            continue
        parts.append(df[["PULocationID", "DOLocationID", "trip_distance"]])
    all_trips = pd.concat(parts, ignore_index=True)

    observed = (
        all_trips.groupby(["PULocationID", "DOLocationID"], as_index=False)["trip_distance"]
        .mean()
        .rename(columns={"trip_distance": "avg_distance"})
    )
    observed["source"] = "observed"

    zone_borough = zones.set_index("LocationID")["Borough"]
    all_trips["pu_borough"] = all_trips["PULocationID"].map(zone_borough)
    all_trips["do_borough"] = all_trips["DOLocationID"].map(zone_borough)
    borough_avg = (
        all_trips.groupby(["pu_borough", "do_borough"], as_index=False)["trip_distance"]
        .mean()
        .rename(columns={"trip_distance": "borough_avg_distance"})
    )
    citywide_avg = float(all_trips["trip_distance"].mean())

    return observed, borough_avg, citywide_avg, zone_borough


def cost_lookup(pu, do, observed_map, borough_map, zone_borough, citywide_avg):
    key = (pu, do)
    if key in observed_map:
        return observed_map[key], "observed"
    bkey = (zone_borough.get(pu), zone_borough.get(do))
    if bkey in borough_map:
        return borough_map[bkey], "borough_fallback"
    return citywide_avg, "citywide_fallback"
