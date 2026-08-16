"""Tier-3 (optional) emissions proxy — see docs/innovation_scoring.md item I.

IMPORTANT: this is a documented ORDER-OF-MAGNITUDE PROXY, not measured vehicle telemetry.
TLC trip data contains no fuel-consumption or emissions data of any kind. The constant
below (a commonly cited rough estimate for an average urban passenger vehicle, ~400 g
CO2 per mile driven) is used ONLY to convert already-computed repositioning DISTANCE
(itself an empirical proxy — see docs/limitations.md) into an illustrative emissions
figure. It should never be read as a precise or validated environmental measurement.
"""
from __future__ import annotations

import pandas as pd

CO2_GRAMS_PER_MILE_PROXY = 400.0  # documented assumption, not measured


def add_emissions_estimate(policy_df: pd.DataFrame) -> pd.DataFrame:
    df = policy_df.copy()
    df["estimated_reposition_co2_kg"] = (df["total_reposition_cost"] * CO2_GRAMS_PER_MILE_PROXY) / 1000.0
    return df


if __name__ == "__main__":
    df = pd.read_csv("benchmarks/results/policy_comparison.csv")
    out = add_emissions_estimate(df)
    out.to_csv("benchmarks/results/policy_comparison_with_emissions.csv", index=False)
    print(out[["policy", "total_reposition_cost", "estimated_reposition_co2_kg"]].to_string(index=False))
