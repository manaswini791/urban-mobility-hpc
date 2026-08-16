"""Real, executed benchmark driver for Kernel 1 (spatio-temporal aggregation).

Produces benchmarks/results/kernel1_aggregation.csv with ONLY measured numbers — see
docs/limitations.md for the documented hardware this ran on (2 vCPU / 7.8 GB RAM sandbox).
Worker counts above the physical core count (2) deliberately oversubscribe the machine —
this is intentional: it is how this project demonstrates the "cost of parallelism"
(more workers is not always better) requested in the upgrade brief, using REAL measurements
rather than an assumed curve.

Runs in chunks (by dataset size) via --sizes so each invocation finishes in a bounded time;
results are appended to the same CSV across invocations.
"""
from __future__ import annotations

import sys
import os
import glob
import argparse
import statistics as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.aggregation.sequential import run_sequential  # noqa: E402
from src.aggregation.parallel_mp import run_parallel  # noqa: E402
from src.hpc.metrics import timed_run, speedup, efficiency  # noqa: E402

DATA_DIR = "data/raw/synthetic"
OUT_CSV = "benchmarks/results/kernel1_aggregation.csv"
BIN_MINUTES = 30
WORKER_COUNTS = [1, 2, 4, 8]
PHYSICAL_CORES = os.cpu_count()


def get_files(n_months):
    return sorted(glob.glob(os.path.join(DATA_DIR, "*.parquet")))[:n_months]


def run_matrix(dataset_sizes, worker_counts=WORKER_COUNTS, repeats=2):
    rows = []
    for n_months in dataset_sizes:
        files = get_files(n_months)
        if not files:
            continue
        baseline_time = None
        n_rows_est = None

        for p in worker_counts:
            times, mem, cpu = [], [], []
            for rep in range(repeats):
                if p == 1:
                    stats = timed_run(run_sequential, files, BIN_MINUTES, n_workers=1)
                else:
                    stats = timed_run(run_parallel, files, BIN_MINUTES, p, n_workers=p)
                times.append(stats.wall_time_s)
                mem.append(stats.peak_rss_mb)
                cpu.append(stats.mean_cpu_percent)
                n_rows_est = stats.extra.get("result_len")
                print(f"[kernel1] months={n_months} workers={p} rep={rep+1}/{repeats} "
                      f"time={stats.wall_time_s:.2f}s mem={stats.peak_rss_mb:.0f}MB", flush=True)

            mean_t = st.mean(times)
            std_t = st.pstdev(times) if len(times) > 1 else 0.0
            if p == 1:
                baseline_time = mean_t
            s_p = speedup(baseline_time, mean_t) if baseline_time is not None else None
            e_p = efficiency(s_p, p) if s_p is not None else None

            rows.append(
                {
                    "kernel": "aggregation",
                    "strategy": "multiprocessing" if p > 1 else "sequential",
                    "n_months": n_months,
                    "n_files": len(files),
                    "rows_out": n_rows_est,
                    "workers": p,
                    "physical_cores": PHYSICAL_CORES,
                    "oversubscribed": p > PHYSICAL_CORES,
                    "mean_time_s": round(mean_t, 4),
                    "std_time_s": round(std_t, 4),
                    "speedup": round(s_p, 3) if s_p is not None else None,
                    "efficiency": round(e_p, 3) if e_p is not None else None,
                    "peak_rss_mb": round(st.mean(mem), 1),
                    "mean_cpu_percent": round(st.mean(cpu), 1),
                    "repeats": repeats,
                }
            )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 3, 6, 12, 24])
    ap.add_argument("--workers", type=int, nargs="+", default=WORKER_COUNTS)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows = run_matrix(args.sizes, args.workers, args.repeats)
    import pandas as pd

    df = pd.DataFrame(rows)
    write_header = not os.path.exists(OUT_CSV)
    df.to_csv(OUT_CSV, mode="a" if not write_header else "w", header=write_header, index=False)
    print(f"\nAppended {len(df)} rows to {OUT_CSV}")
    print(df.to_string(index=False))
