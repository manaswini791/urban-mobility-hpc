"""Real, executed benchmark driver for Kernel 3 (scenario x policy simulation) — sequential
vs multiprocessing across the scenario grid in src/simulation/scenarios.py.
"""
from __future__ import annotations

import sys
import os
import json
import time
import itertools
import argparse
import multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.simulation.scenarios import SCENARIO_GRID, POLICIES_TO_TEST  # noqa: E402
from src.simulation.engine import init_worker, run_one, _STATE  # noqa: E402
from src.optimization.windows import make_cost_fn  # noqa: E402


def load_inputs():
    import pandas as pd

    imb = pd.read_parquet("data/processed/imbalance_test.parquet")
    observed = pd.read_parquet("data/processed/cost_observed.parquet")
    borough_avg = pd.read_parquet("data/processed/cost_borough_avg.parquet")
    meta = json.load(open("data/processed/cost_meta.json"))
    zone_borough = {int(k): v for k, v in meta["zone_borough"].items()}
    cost_fn = make_cost_fn(observed, borough_avg, zone_borough, meta["citywide_avg"])
    return imb, cost_fn, zone_borough


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--out-results", default="benchmarks/results/kernel3_scenario_outcomes.csv")
    ap.add_argument("--out-bench", default="benchmarks/results/kernel3_benchmark.csv")
    ap.add_argument("--baseline-time", type=float, default=None, help="known T(1) from a prior run, for speedup calc when workers=1 is not in this invocation")
    args = ap.parse_args()

    imb, cost_fn, zone_borough = load_inputs()
    tasks = list(itertools.product(SCENARIO_GRID, POLICIES_TO_TEST))
    print(f"{len(tasks)} (scenario, policy) combinations to run")

    bench_rows = []
    final_results = None
    baseline_time = args.baseline_time

    for p in args.workers:
        t0 = time.time()
        if p == 1:
            init_worker(imb, cost_fn, zone_borough)
            results = [run_one(t) for t in tasks]
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=p, initializer=init_worker, initargs=(imb, cost_fn, zone_borough)) as pool:
                results = pool.map(run_one, tasks)
        dt = time.time() - t0
        if p == 1:
            baseline_time = dt
            final_results = results
        speedup = baseline_time / dt if baseline_time else None
        efficiency = speedup / p if speedup else None
        bench_rows.append(
            {
                "kernel": "simulation",
                "workers": p,
                "n_tasks": len(tasks),
                "physical_cores": os.cpu_count(),
                "oversubscribed": p > os.cpu_count(),
                "time_s": round(dt, 3),
                "speedup": round(speedup, 3) if speedup else None,
                "efficiency": round(efficiency, 3) if efficiency else None,
            }
        )
        print(f"workers={p}  time={dt:.3f}s  speedup={speedup}")

    import pandas as pd

    os.makedirs(os.path.dirname(args.out_results), exist_ok=True)
    if final_results is not None:
        write_header = not os.path.exists(args.out_results)
        pd.DataFrame(final_results).to_csv(args.out_results, mode="a" if not write_header else "w", header=write_header, index=False)
    write_header = not os.path.exists(args.out_bench)
    pd.DataFrame(bench_rows).to_csv(args.out_bench, mode="a" if not write_header else "w", header=write_header, index=False)
    print(f"\nWrote/appended {args.out_results} and {args.out_bench}")
    print(pd.DataFrame(bench_rows).to_string(index=False))


if __name__ == "__main__":
    main()
