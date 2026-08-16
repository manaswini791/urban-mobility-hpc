"""Kernel 3: one (scenario, policy) combination = one independent unit of work. Running
many combinations is the parameter-sweep / embarrassingly-parallel pattern described in
docs/architecture.md — each task needs only the shared read-only inputs (imbalance table,
cost function, zone-borough map) and returns a small summary dict; no inter-task
communication is needed until the final gather.
"""
from __future__ import annotations

import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.simulation.scenarios import apply_scenario  # noqa: E402
from src.optimization.windows import build_time_windows  # noqa: E402
from src.optimization.rebalance import greedy_rebalance, lp_rebalance, evaluate_policy_outcome  # noqa: E402

_STATE = {}  # populated once per worker process via init_worker (avoids re-pickling large inputs per task)


def init_worker(imbalance_df, cost_fn, zone_borough):
    _STATE["imbalance_df"] = imbalance_df
    _STATE["cost_fn"] = cost_fn
    _STATE["zone_borough"] = zone_borough


def run_one(task):
    scenario, policy_name = task
    imbalance_df = _STATE["imbalance_df"]
    cost_fn = _STATE["cost_fn"]
    zone_borough = _STATE["zone_borough"]

    perturbed = apply_scenario(imbalance_df, zone_borough, scenario)
    windows = build_time_windows(perturbed, min_magnitude=1.0)

    total_cost = 0.0
    total_delivered = 0.0
    total_deficit = 0.0
    for tb, src, snk in windows:
        if policy_name == "no_rebalancing":
            result = {"flows": {}, "total_cost": 0.0, "unmet_deficit": sum(snk.values())}
        elif policy_name == "greedy":
            result = greedy_rebalance(src, snk, cost_fn)
        elif policy_name == "lp_optimal":
            result = lp_rebalance(src, snk, cost_fn)
        elif policy_name == "lp_fair_50":
            result = lp_rebalance(src, snk, cost_fn, fairness_min_frac=0.5)
        else:
            raise ValueError(policy_name)
        outcome = evaluate_policy_outcome(result, snk)
        total_cost += outcome["total_cost"] or 0.0
        total_delivered += outcome["delivered"]
        total_deficit += outcome["total_deficit"]

    return {
        "scenario": scenario["name"],
        "policy": policy_name,
        "n_windows": len(windows),
        "total_reposition_cost": round(total_cost, 2),
        "total_delivered": round(total_delivered, 2),
        "total_deficit": round(total_deficit, 2),
        "coverage_frac": round(total_delivered / total_deficit, 4) if total_deficit > 0 else 1.0,
    }
