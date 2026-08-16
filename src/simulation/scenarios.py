"""What-if scenario definitions for Kernel 3.

Every "shock" here is a SYNTHETIC, PARAMETERIZED perturbation of the observed/derived
imbalance table — never claimed as an observed event. See docs/limitations.md. This
directly implements the upgrade brief's disruption-aware / resilience testing requirement
(policy D) as a labeled scenario family within the same engine used for ordinary
what-if analysis (reallocation %, demand surge %) rather than a separate subsystem.
"""
from __future__ import annotations

import pandas as pd

AIRPORT_ZONES = {132, 138, 1}  # JFK, LaGuardia, Newark (official LocationIDs)


def apply_scenario(imbalance_df: pd.DataFrame, zone_borough: dict, scenario: dict) -> pd.DataFrame:
    """Returns a modified copy of imbalance_df with the scenario's perturbation applied
    to `imbalance_confidence_weighted` (the quantity the optimization layer consumes)."""
    df = imbalance_df.copy()
    kind = scenario.get("disruption", "none")

    if kind == "airport_surge":
        mask = df["zone"].isin(AIRPORT_ZONES)
        df.loc[mask, "imbalance_confidence_weighted"] *= (1 + scenario.get("surge_frac", 0.3))
    elif kind == "manhattan_event_surge":
        mask = df["zone"].map(zone_borough) == "Manhattan"
        df.loc[mask, "imbalance_confidence_weighted"] *= (1 + scenario.get("surge_frac", 0.3))
    elif kind == "borough_fleet_reduction":
        borough = scenario.get("borough", "Brooklyn")
        mask = (df["zone"].map(zone_borough) == borough) & (df["imbalance_confidence_weighted"] < 0)
        # reduce available surplus (sources) in the affected borough -> less supply to draw from
        df.loc[mask, "imbalance_confidence_weighted"] *= (1 - scenario.get("reduction_frac", 0.4))
    elif kind == "citywide_demand_surge":
        df["imbalance_confidence_weighted"] = df["imbalance_confidence_weighted"].where(
            df["imbalance_confidence_weighted"] <= 0,
            df["imbalance_confidence_weighted"] * (1 + scenario.get("surge_frac", 0.2)),
        )
    elif kind == "none":
        pass
    else:
        raise ValueError(f"unknown disruption kind: {kind}")

    # reallocation_pct: fraction of surplus the operator is willing/able to actually move
    realloc = scenario.get("reallocation_pct", 1.0)
    if realloc < 1.0:
        surplus_mask = df["imbalance_confidence_weighted"] < 0
        df.loc[surplus_mask, "imbalance_confidence_weighted"] *= realloc

    return df


SCENARIO_GRID = [
    {"name": "baseline_no_shock", "disruption": "none", "reallocation_pct": 1.0},
    {"name": "realloc_10pct", "disruption": "none", "reallocation_pct": 0.10},
    {"name": "realloc_20pct", "disruption": "none", "reallocation_pct": 0.20},
    {"name": "realloc_30pct", "disruption": "none", "reallocation_pct": 0.30},
    {"name": "airport_surge_30", "disruption": "airport_surge", "surge_frac": 0.30, "reallocation_pct": 1.0},
    {"name": "airport_surge_50", "disruption": "airport_surge", "surge_frac": 0.50, "reallocation_pct": 1.0},
    {"name": "manhattan_event_surge_30", "disruption": "manhattan_event_surge", "surge_frac": 0.30, "reallocation_pct": 1.0},
    {"name": "manhattan_event_surge_50", "disruption": "manhattan_event_surge", "surge_frac": 0.50, "reallocation_pct": 1.0},
    {"name": "brooklyn_fleet_reduction_40", "disruption": "borough_fleet_reduction", "borough": "Brooklyn", "reduction_frac": 0.40, "reallocation_pct": 1.0},
    {"name": "bronx_fleet_reduction_40", "disruption": "borough_fleet_reduction", "borough": "Bronx", "reduction_frac": 0.40, "reallocation_pct": 1.0},
    {"name": "citywide_surge_20", "disruption": "citywide_demand_surge", "surge_frac": 0.20, "reallocation_pct": 1.0},
    {"name": "citywide_surge_30_realloc_20", "disruption": "citywide_demand_surge", "surge_frac": 0.30, "reallocation_pct": 0.20},
]

POLICIES_TO_TEST = ["no_rebalancing", "greedy", "lp_optimal", "lp_fair_50"]
