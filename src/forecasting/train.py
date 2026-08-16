"""Train the demand forecaster: gradient-boosted point forecast + quantile forecasts for
uncertainty, evaluated against a seasonal-naive baseline. See docs/architecture.md (Part J
equivalent) for why HistGradientBoostingRegressor was chosen over ARIMA/ST-GNN for this
project's HPC-budget allocation.
"""
from __future__ import annotations

import sys
import os
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.forecasting.features import build_feature_table, FEATURE_COLUMNS, TARGET_COLUMN, train_test_split_by_time  # noqa: E402

MODEL_DIR = "data/processed/models"


def seasonal_naive_baseline(df: pd.DataFrame) -> np.ndarray:
    """Predict this bin's demand as last week's same-time-bin demand (lag_1week);
    falls back to lag_1day, then lag_1, when history is unavailable — a standard,
    zero-training baseline any forecaster must beat to be worth using."""
    pred = df["lag_1week"].copy()
    pred = pred.fillna(df["lag_1day"])
    pred = pred.fillna(df["lag_1"])
    pred = pred.fillna(0)
    return pred.values


def evaluate(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    denom = np.clip(y_true, 1, None)
    mape = float(np.mean(np.abs(y_true - y_pred) / denom) * 100)
    print(f"[{label}] MAE={mae:.3f}  RMSE={rmse:.3f}  MAPE={mape:.1f}%")
    return {"label": label, "mae": mae, "rmse": rmse, "mape": mape}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg-path", default="data/processed/zone_timebin_demand_supply.parquet")
    ap.add_argument("--neighbors-path", default="data/processed/zone_neighbors.json")
    ap.add_argument("--bin-minutes", type=int, default=30)
    ap.add_argument("--out-dir", default=MODEL_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    agg = pd.read_parquet(args.agg_path)[["time_bin", "zone", "demand_count", "supply_count"]]
    with open(args.neighbors_path) as fh:
        neighbors = json.load(fh)

    print("Building feature table (lag + calendar + OD-flow-neighbor features)...")
    full = build_feature_table(agg, args.bin_minutes, neighbors)
    train, test = train_test_split_by_time(full, test_frac=0.15)
    print(f"train rows={len(train):,}  test rows={len(test):,}")

    Xtr, ytr = train[FEATURE_COLUMNS], train[TARGET_COLUMN]
    Xte, yte = test[FEATURE_COLUMNS], test[TARGET_COLUMN]

    results = []

    # Baseline
    base_pred = seasonal_naive_baseline(test)
    results.append(evaluate(yte.values, base_pred, "seasonal_naive_baseline"))

    # Point forecaster
    point_model = HistGradientBoostingRegressor(
        loss="squared_error", max_depth=8, max_iter=200, learning_rate=0.08, random_state=0
    )
    point_model.fit(Xtr, ytr)
    point_pred = np.clip(point_model.predict(Xte), 0, None)
    results.append(evaluate(yte.values, point_pred, "gbm_point_forecast"))

    # Quantile forecasters (10th / 90th percentile) for uncertainty
    q_lo = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, max_depth=8, max_iter=150, learning_rate=0.08, random_state=0)
    q_hi = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_depth=8, max_iter=150, learning_rate=0.08, random_state=0)
    q_lo.fit(Xtr, ytr)
    q_hi.fit(Xtr, ytr)
    pred_lo = np.clip(q_lo.predict(Xte), 0, None)
    pred_hi = np.clip(q_hi.predict(Xte), 0, None)
    coverage = float(np.mean((yte.values >= pred_lo) & (yte.values <= pred_hi)) * 100)
    interval_width = float(np.mean(pred_hi - pred_lo))
    print(f"[quantile_interval] 80% interval empirical coverage={coverage:.1f}%  mean width={interval_width:.2f}")

    # Save everything downstream stages need
    import joblib

    joblib.dump(point_model, os.path.join(args.out_dir, "point_model.joblib"))
    joblib.dump(q_lo, os.path.join(args.out_dir, "quantile_lo_model.joblib"))
    joblib.dump(q_hi, os.path.join(args.out_dir, "quantile_hi_model.joblib"))

    test_out = test[["time_bin", "zone", "demand_count", "supply_count"]].copy()
    test_out["pred_demand"] = point_pred
    test_out["pred_demand_lo"] = pred_lo
    test_out["pred_demand_hi"] = pred_hi
    test_out["pred_uncertainty_width"] = pred_hi - pred_lo
    test_out["seasonal_naive_pred"] = base_pred
    test_out.to_parquet(os.path.join(args.out_dir, "..", "forecast_test_predictions.parquet"), index=False)

    metrics = {
        "n_train": len(train),
        "n_test": len(test),
        "results": results,
        "quantile_interval_coverage_pct": coverage,
        "quantile_interval_mean_width": interval_width,
        "feature_importance": dict(
            zip(FEATURE_COLUMNS, [None] * len(FEATURE_COLUMNS))
        ),  # HistGBR has no native feature_importances_; see docs/limitations.md
    }
    with open(os.path.join(args.out_dir, "forecast_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    print(f"Saved models and metrics to {args.out_dir}")


if __name__ == "__main__":
    main()
