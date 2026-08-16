"""Build the processed zone x time-bin dataset used by forecasting/imbalance/optimization.

Uses the already-validated Kernel-1 aggregation code (src/aggregation) so the "production"
dataset and the benchmarked dataset are produced by the exact same pipeline.
"""
from __future__ import annotations

import sys
import os
import json
import glob
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.aggregation.parallel_mp import run_parallel  # noqa: E402
from src.aggregation.od_flow import build_od_flow, top_k_neighbors  # noqa: E402

ZONE_LOOKUP = "data/reference/taxi_zone_lookup.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/synthetic")
    ap.add_argument("--n-months", type=int, default=6)
    ap.add_argument("--bin-minutes", type=int, default=30)
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.parquet")))[: args.n_months]
    print(f"Building processed dataset from {len(files)} file(s): {[os.path.basename(f) for f in files]}")

    import pandas as pd

    agg = run_parallel(files, args.bin_minutes, args.workers)
    zones = pd.read_csv(ZONE_LOOKUP)
    agg = agg.merge(zones, left_on="zone", right_on="LocationID", how="left")
    agg_path = os.path.join(args.out_dir, "zone_timebin_demand_supply.parquet")
    agg.to_parquet(agg_path, index=False)
    print(f"wrote {agg_path} ({len(agg):,} rows)")

    od = build_od_flow(files)
    od_path = os.path.join(args.out_dir, "od_flow.parquet")
    od.to_parquet(od_path, index=False)
    neighbors = top_k_neighbors(od, k=5)
    neigh_path = os.path.join(args.out_dir, "zone_neighbors.json")
    with open(neigh_path, "w") as fh:
        json.dump(neighbors, fh)
    print(f"wrote {od_path} ({len(od):,} OD pairs) and {neigh_path} ({len(neighbors)} zones with neighbors)")


if __name__ == "__main__":
    main()
