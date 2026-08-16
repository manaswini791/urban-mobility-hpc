"""Tier-3 (optional) lightweight concept-drift monitor — see docs/innovation_scoring.md
item H. NOT a full online-learning system: this computes a rolling forecast-error signal
over the test period and flags days where error is anomalously high relative to the
model's own recent history, using the ALREADY-COMPUTED predictions from
src/forecasting/train.py (data/processed/forecast_test_predictions.parquet).
"""
from __future__ import annotations

import pandas as pd
import numpy as np


def rolling_error_drift(test_pred_df: pd.DataFrame, window_days: int = 3, z_threshold: float = 2.0) -> pd.DataFrame:
    df = test_pred_df.copy()
    df["abs_error"] = (df["demand_count"] - df["pred_demand"]).abs()
    daily = df.groupby(df["time_bin"].dt.date)["abs_error"].mean().rename("daily_mae").reset_index()
    daily.columns = ["date", "daily_mae"]
    daily["rolling_mean"] = daily["daily_mae"].rolling(window_days, min_periods=1).mean()
    daily["rolling_std"] = daily["daily_mae"].rolling(window_days, min_periods=2).std().fillna(0)
    daily["z"] = (daily["daily_mae"] - daily["rolling_mean"].shift(1)) / daily["rolling_std"].shift(1).replace(0, np.nan)
    daily["drift_flag"] = daily["z"] > z_threshold
    return daily


if __name__ == "__main__":
    test = pd.read_parquet("data/processed/forecast_test_predictions.parquet")
    daily = rolling_error_drift(test)
    daily.to_csv("benchmarks/results/drift_monitor_daily.csv", index=False)
    n_drift = int(daily["drift_flag"].sum())
    print(f"Evaluated {len(daily)} test days; flagged {n_drift} as drift days (z > 2.0 vs. own rolling history).")
    print(daily.to_string(index=False))
