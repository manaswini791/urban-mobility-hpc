"""Kernel 2 granularity experiment: does batching multiple time-window LP solves into
one task-per-worker (coarser granularity) recover the speedup that per-window tasking
(src/optimization/parallel_windows.py) loses to process/IPC overhead? Run as a script
(not via `python -c`) so worker processes under the `spawn` context can import the batch
function by module reference.
"""
from __future__ import annotations

import sys
import os
import time
import json
import argparse
import multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.optimization.windows import build_time_windows, make_cost_fn  # noqa: E402
from src.optimization.rebalance import lp_rebalance  # noqa: E402

_COST_FN = None


def _init_worker(cost_fn):
    global _COST_FN
    _COST_FN = cost_fn


def batch_solve(batch):
    return [(tb, lp_rebalance(src, snk, _COST_FN)) for tb, src, snk in batch]


def load_cost_fn():
    import pandas as pd

    observed = pd.read_parquet("data/processed/cost_observed.parquet")
    borough_avg = pd.read_parquet("data/processed/cost_borough_avg.parquet")
    meta = json.load(open("data/processed/cost_meta.json"))
    zone_borough = {int(k): v for k, v in meta["zone_borough"].items()}
    return make_cost_fn(observed, borough_avg, zone_borough, meta["citywide_avg"])


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-csv", default="benchmarks/results/kernel2_granularity.csv")
    args = ap.parse_args()

    imb = pd.read_parquet("data/processed/imbalance_test.parquet")
    windows = build_time_windows(imb, 1.0)
    cost_fn = load_cost_fn()
    global _COST_FN
    _COST_FN = cost_fn  # so the workers==1 (in-process) path below can call batch_solve directly

    rows = []
    # fine-grained: one window per task (via lp_rebalance directly, sequential baseline == workers=1)
    for n_workers in [1, 2, 4, 8]:
        for granularity, batches in [
            ("fine (1 window/task)", [[w] for w in windows]),
            ("coarse (N/workers windows/task)", [windows[i::n_workers] for i in range(n_workers)]),
        ]:
            ctx = mp.get_context("spawn")
            t0 = time.time()
            if n_workers == 1:
                results = [batch_solve(b) for b in batches]
            else:
                with ctx.Pool(processes=n_workers, initializer=_init_worker, initargs=(cost_fn,)) as pool:
                    results = pool.map(batch_solve, batches)
            dt = time.time() - t0
            n_solved = sum(len(r) for r in results)
            rows.append({"workers": n_workers, "granularity": granularity, "n_windows": n_solved, "time_s": round(dt, 4)})
            print(f"workers={n_workers:2d}  {granularity:35s}  time={dt:.3f}s  windows={n_solved}")

    df = pd.DataFrame(rows)
    baseline = df[(df.workers == 1)].set_index("granularity")["time_s"].iloc[0]
    df["speedup_vs_seq"] = round(baseline / df["time_s"], 3)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
