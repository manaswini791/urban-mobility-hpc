"""Supply-demand imbalance index.

IMPORTANT — observed vs. derived (see docs/limitations.md, this is repeated deliberately):
  - `demand_count` / `pred_demand` are DERIVED FROM OBSERVED pickups (real signal).
  - `supply_count` is a DERIVED PROXY: recent drop-offs in a zone, standing in for "vehicles
    that recently became available nearby." TLC historical data contains no record of idle
    vehicles, vehicle GPS, or unmet demand — this proxy is an assumption, not a measurement,
    and is labeled as such everywhere it is used.

imbalance = confidence_weighted(pred_demand) - supply_proxy
  confidence weight = 1 / (1 + normalized_uncertainty_width), so a zone with a high but
  very uncertain forecast is discounted relative to an equally-high but confident forecast
  — directly implementing the "high demand/high confidence vs. high demand/high
  uncertainty" distinction requested in the upgrade brief.
"""
from __future__ import annotations

import pandas as pd
import numpy as np


def compute_imbalance(df: pd.DataFrame) -> pd.DataFrame:
    """df must have columns: time_bin, zone, pred_demand, pred_uncertainty_width, supply_count."""
    out = df.copy()
    w = out["pred_uncertainty_width"].clip(lower=0)
    w_norm = w / (w.median() if w.median() > 0 else 1.0)
    out["confidence_weight"] = 1.0 / (1.0 + w_norm)  # in (0, 1], 1 = perfectly confident
    out["confidence_weighted_demand"] = out["pred_demand"] * out["confidence_weight"]
    out["imbalance_raw"] = out["pred_demand"] - out["supply_count"]
    out["imbalance_confidence_weighted"] = out["confidence_weighted_demand"] - out["supply_count"]
    out["imbalance_flag"] = np.select(
        [out["imbalance_confidence_weighted"] > 5, out["imbalance_confidence_weighted"] < -5],
        ["deficit", "surplus"],
        default="balanced",
    )
    return out


def surge_flags(agg: pd.DataFrame, bin_minutes: int, z_threshold: float = 2.5) -> pd.DataFrame:
    """Rate-of-change surge/hotspot detection: flag (zone, time_bin) pairs where demand
    is rising unusually fast relative to that zone's own recent history (z-score of the
    bin-over-bin change), rather than only reporting an absolute demand level."""
    df = agg.sort_values(["zone", "time_bin"]).copy()
    g = df.groupby("zone", group_keys=False)
    df["demand_diff"] = g["demand_count"].diff()
    diff_stats = df.groupby("zone")["demand_diff"].agg(["mean", "std"]).rename(columns={"mean": "diff_mean", "std": "diff_std"})
    df = df.merge(diff_stats, on="zone", how="left")
    df["diff_std"] = df["diff_std"].replace(0, np.nan)
    df["surge_z"] = (df["demand_diff"] - df["diff_mean"]) / df["diff_std"]
    df["is_surge"] = df["surge_z"] > z_threshold
    return df
