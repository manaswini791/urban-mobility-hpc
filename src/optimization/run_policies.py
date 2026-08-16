"""Run all rebalancing policies across every time window in the evaluation period and
aggregate outcomes — this both (a) answers RQ4/RQ5 (does optimization beat greedy? what
is the efficiency/fairness trade-off?) and (b) is reused as the base of Kernel 3's policy
comparison / what-if engine.
"""
from __future__ import annotations

import sys
import os
import json
import argparse
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.optimization.windows import build_time_windows, make_cost_fn  # noqa: E402
from src.optimization.rebalance import greedy_rebalance, lp_rebalance, evaluate_policy_outcome  # noqa: E402

POLICIES = {
    "no_rebalancing": None,  # special-cased below
    "greedy": lambda src, snk, cost_fn: greedy_rebalance(src, snk, cost_fn),
    "lp_optimal": lambda src, snk, cost_fn: lp_rebalance(src, snk, cost_fn),
    "lp_fair_50": lambda src, snk, cost_fn: lp_rebalance(src, snk, cost_fn, fairness_min_frac=0.5),
    "lp_fair_80": lambda src, snk, cost_fn: lp_rebalance(src, snk, cost_fn, fairness_min_frac=0.8),
}


def load_cost_fn():
    observed = pd.read_parquet("data/processed/cost_observed.parquet")
    borough_avg = pd.read_parquet("data/processed/cost_borough_avg.parquet")
    meta = json.load(open("data/processed/cost_meta.json"))
    zone_borough = {int(k): v for k, v in meta["zone_borough"].items()}
    return make_cost_fn(observed, borough_avg, zone_borough, meta["citywide_avg"])


def run_all_policies(windows, cost_fn):
    rows = []
    for policy_name, fn in POLICIES.items():
        total_cost = 0.0
        total_delivered = 0.0
        total_deficit = 0.0
        zone_coverage = {}  # zone -> [delivered, deficit] for fairness/CV metric
        for tb, src, snk in windows:
            if policy_name == "no_rebalancing":
                result = {"flows": {}, "total_cost": 0.0, "unmet_deficit": sum(snk.values())}
            else:
                result = fn(src, snk, cost_fn)
            outcome = evaluate_policy_outcome(result, snk)
            total_cost += outcome["total_cost"] or 0.0
            total_delivered += outcome["delivered"]
            total_deficit += outcome["total_deficit"]
            for (i, j), amt in result["flows"].items():
                zone_coverage.setdefault(j, [0.0, 0.0])
                zone_coverage[j][0] += amt
            for j, need in snk.items():
                zone_coverage.setdefault(j, [0.0, 0.0])
                zone_coverage[j][1] += need

        # zone-level coverage fraction -> coefficient of variation as a fairness/service-disparity metric
        import numpy as np

        cov_fracs = [d / n if n > 0 else 1.0 for d, n in zone_coverage.values()]
        cv = float(np.std(cov_fracs) / np.mean(cov_fracs)) if np.mean(cov_fracs) > 0 else float("nan")

        rows.append(
            {
                "policy": policy_name,
                "n_windows": len(windows),
                "total_reposition_cost": round(total_cost, 2),
                "total_delivered": round(total_delivered, 2),
                "total_deficit": round(total_deficit, 2),
                "coverage_frac": round(total_delivered / total_deficit, 4) if total_deficit > 0 else 1.0,
                "service_disparity_cv": round(cv, 4),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--imbalance-path", default="data/processed/imbalance_test.parquet")
    ap.add_argument("--min-magnitude", type=float, default=1.0)
    ap.add_argument("--out-csv", default="benchmarks/results/policy_comparison.csv")
    args = ap.parse_args()

    imb = pd.read_parquet(args.imbalance_path)
    windows = build_time_windows(imb, args.min_magnitude)
    cost_fn = load_cost_fn()
    print(f"Evaluating {len(POLICIES)} policies across {len(windows)} time windows...")
    df = run_all_policies(windows, cost_fn)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))
